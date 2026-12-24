#!/usr/bin/env python3
"""ACL 4.0 Targeted High-Leverage Experiments (Script A, ~15 min on A100-40GB):
  Part 1a: Non-circular Stop-Gate Delta_stop = log P(STOP) - log P(CONT) distribution & AUROC
           across K=2 Correct Stops, K=3 Premature Stops, and K=3 Correct Continues
           (BlendATIS Slots-First, BlendSNIPS Slots-First, BlendATIS Intents-First exact nats).
  Part 1b: Full Stop-Penalty Pareto Curve beta in {0, -1, -2, -3, -4, -5, -6, -8} on
           MixATIS Dev/Test (ID over-prediction cost) & BlendATIS (K=2, K=3, In-Vocab OOD)
           + Verification per-trigger & amortized latency profile.
  Part 1c: BlendSNIPS Stop-Debiased PoE (filling Table 3b dashes)
           + NLU++ 5-fold granular breakdown (Multi OA, K=0/1/2/3/4+, trigger rate, Full vs w/o Verify McNemar).
  Part 2 : Single-View Cardinality Prediction Baseline (View G + Linear/MLP Count Head -> Decode_G(K_hat))
           on BOTH MixATIS/BlendATIS and MixSNIPS/BlendSNIPS (standard & class-balanced CE).
  Part 3 : Causal Training-Prior K-Distribution Intervention on MixATIS (10% vs 27% vs 50% K=3
           at identical 400 optimizer steps): dose-response on Delta_stop, K=3 Greedy, Pre-Stop Top-1/3,
           Oracle-K, and K=2/ID over-prediction cost.
"""
from __future__ import annotations

from collections import Counter
import gc
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from peft import PeftModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

REPO_ROOT = Path("/content/slu-acl")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comppoe.constrained_decode import ExactKSourceLatticeState, ExactSourceLatticeProcessor, _ensure_prefix_tables
from comppoe.data import (
    compute_slu_metrics,
    factorized_slots_first_target,
    format_slots_first_prompt,
    load_benchmark_splits,
    load_nlupp_fold,
    parse_factorized,
)
from comppoe.poe_fusion import _view_g_intent_score, mcnemar_exact
from comppoe.view_d import load_base_causal_lm, load_tokenizer
from comppoe.view_g import generate_view_g, train_view_g

OUT_DIR = Path("/content/drive/MyDrive/thesis_work/a100_acl40_final")
OUT_PATH = OUT_DIR / "acl40_round2_mechanism_and_baselines.json"
MODEL_PATH = "/content/models/Llama-3.1-8B-Instruct"


class ExactKProcessor(ExactSourceLatticeProcessor):
    def __init__(self, tokenizer: Any, tokens: Sequence[str], schema: Dict[str, Any], prompt_len: int, exact_k: int):
        self.state = ExactKSourceLatticeState(tokens, schema, exact_k=exact_k)
        self.prompt_len = prompt_len
        self.eos_id = tokenizer.eos_token_id
        _ensure_prefix_tables(tokenizer)
        self.id_bytes = tokenizer._comppoe_id_bytes
        self.t1 = tokenizer._comppoe_t1
        self.t2 = tokenizer._comppoe_t2


class ClosingBracketBiasProcessor(LogitsProcessor):
    def __init__(self, tokenizer: Any, prompt_lens: Sequence[int], beta: float):
        self.prompt_lens = list(prompt_lens)
        self.beta = float(beta)
        _ensure_prefix_tables(tokenizer)
        self.id_bytes: List[bytes] = tokenizer._comppoe_id_bytes
        self.close_tids = [tid for tid, b in enumerate(self.id_bytes) if b.startswith(b"]") or b.startswith(b'"]')]
        self._close_tensor: Optional[torch.Tensor] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.beta == 0.0:
            return scores
        if self._close_tensor is None or self._close_tensor.device != scores.device:
            self._close_tensor = torch.tensor(self.close_tids, dtype=torch.long, device=scores.device)
        n_vocab = len(self.id_bytes)
        for bi in range(input_ids.size(0)):
            gen_ids = input_ids[bi, self.prompt_lens[bi]:].tolist()
            buf = b"".join(self.id_bytes[t] for t in gen_ids if 0 <= t < n_vocab)
            idx = buf.rfind(b'"intents":[')
            if idx != -1:
                tail = buf[idx + len(b'"intents":['):]
                # Penalize closing bracket once at least one intent string has started (exact unknown-K stop penalty)
                if b"]" not in tail and len(tail) >= 2:
                    scores[bi, self._close_tensor] += self.beta
        return scores


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> Optional[float]:
    if not pos_scores or not neg_scores:
        return None
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    # P(pos > neg) + 0.5 * P(pos == neg)
    diff = pos[:, None] - neg[None, :]
    auc = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))
    return round(auc, 4)


def summarize_dist(vals: Sequence[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "median": round(float(np.median(arr)), 3),
        "q25": round(float(np.percentile(arr, 25)), 3),
        "q75": round(float(np.percentile(arr, 75)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr)), 3),
        "pct_gt_0": round(float(100.0 * np.mean(arr > 0.0)), 2),
    }


def save_progress(results: Dict[str, Any]) -> None:
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def decode_exact_k_one(
    model: Any,
    tokenizer: Any,
    tokens: Sequence[str],
    g_slots: Sequence[Sequence[Any]],
    exact_k: int,
    schema: Dict[str, Any],
    device: torch.device,
    supports_ltk: bool,
    intent_list: Optional[Sequence[str]] = None,
) -> Optional[List[str]]:
    if exact_k == 0:
        return []
    prompt_str = format_slots_first_prompt(tokenizer, tokens, intent_list=intent_list)
    slots_prefix = factorized_slots_first_target({"tokens": list(tokens), "slots": list(g_slots), "intents": []})[:-2]
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = p_ids + tokenizer.encode(slots_prefix, add_special_tokens=False)
    in_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    proc = ExactKProcessor(tokenizer, tokens, schema, prompt_len=len(p_ids), exact_k=exact_k)
    kw: Dict[str, Any] = dict(
        input_ids=in_ids,
        attention_mask=torch.ones_like(in_ids),
        max_new_tokens=80,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        logits_processor=LogitsProcessorList([proc]),
        use_cache=True,
    )
    if supports_ltk:
        kw["logits_to_keep"] = 1
    gen = model.generate(**kw)
    nt = gen[0, len(p_ids):].detach().cpu().tolist()
    if tokenizer.eos_token_id in nt:
        nt = nt[:nt.index(tokenizer.eos_token_id)]
    raw = tokenizer.decode(nt, skip_special_tokens=True).strip()
    pred, err = parse_factorized(raw, tokens, schema, allow_empty_intents=(exact_k == 0))
    return sorted(set(pred["intents"])) if (err is None and pred is not None) else None


@torch.inference_mode()
def measure_delta_stop_groups(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    vg_preds: Dict[str, Dict[str, Any]],
    schema: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Non-circular 3-group Delta_stop = log P(STOP) - log P(CONT) at the EXACT intact BPE boundary
    immediately after the 2nd intent's final character (where Llama-3 BPE chooses '"]}' vs '","')."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    _ensure_prefix_tables(tokenizer)
    id_bytes = tokenizer._comppoe_id_bytes
    # At exact pre-closing-quote boundary, STOP tokens start with b'"]' and CONT tokens start with b'","'
    stop_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b'"]')], dtype=torch.long, device=device)
    cont_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b'","')], dtype=torch.long, device=device)
    pad_id = tokenizer.pad_token_id

    groups: Dict[str, List[Tuple[Dict[str, Any], List[str]]]] = {
        "k2_correct_stop": [],
        "k3_premature_stop": [],
        "k3_correct_continue": [],
    }
    for r in rows:
        uid = r["id"]
        gold = set(r["intents"])
        pred = sorted(set(vg_preds[uid]["intents"]))
        pred_set = set(pred)
        if len(gold) == 2 and pred_set == gold:
            groups["k2_correct_stop"].append((r, pred))
        elif len(gold) == 3 and len(pred) == 2 and pred_set.issubset(gold):
            groups["k3_premature_stop"].append((r, pred))
        elif len(gold) == 3 and pred_set == gold:
            groups["k3_correct_continue"].append((r, pred[:2]))

    def score_batch(items: List[Tuple[Dict[str, Any], List[str]]]) -> List[float]:
        deltas: List[float] = []
        seqs: List[List[int]] = []
        for r, first2 in items:
            uid = r["id"]
            pstr = format_slots_first_prompt(tokenizer, r["tokens"])
            spref = factorized_slots_first_target({"tokens": list(r["tokens"]), "slots": list(vg_preds[uid]["slots"]), "intents": []})[:-2]
            # Strip ONLY the final closing quote of the 2nd intent so BPE boundary before '"]}' vs '","' is 100% intact!
            pref_full = pstr + spref + ",".join(json.dumps(x, ensure_ascii=False) for x in first2)[:-1]
            seqs.append(tokenizer.encode(pref_full, add_special_tokens=False))
        for st in range(0, len(seqs), 32):
            ch = seqs[st:st + 32]
            ml = max(len(s) for s in ch)
            in_ids = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
            lens = []
            for bi, s in enumerate(ch):
                in_ids[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[bi, :len(s)] = 1
                lens.append(len(s) - 1)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = base.model(input_ids=in_ids, attention_mask=attn, use_cache=False).last_hidden_state
            sel_h = h[torch.arange(len(ch), device=device), torch.tensor(lens, device=device), :]
            logp = F.log_softmax(base.lm_head(sel_h).float(), dim=-1)
            lp_stop = torch.logsumexp(logp[:, stop_tids], dim=-1)
            lp_cont = torch.logsumexp(logp[:, cont_tids], dim=-1)
            deltas.extend((lp_stop - lp_cont).detach().cpu().tolist())
        return deltas

    d_k2 = score_batch(groups["k2_correct_stop"])
    d_k3_prem = score_batch(groups["k3_premature_stop"])
    d_k3_cont = score_batch(groups["k3_correct_continue"])
    d_k3_all = d_k3_prem + d_k3_cont

    # Optimal threshold accuracy separating K=2 Correct Stop vs K=3 Premature Stop
    return {
        "k2_correct_stop": summarize_dist(d_k2),
        "k3_premature_stop": summarize_dist(d_k3_prem),
        "k3_correct_continue": summarize_dist(d_k3_cont),
        "auroc_k2stop_vs_k3prem": compute_auroc(d_k2, d_k3_prem),
        "auroc_k2stop_vs_k3all": compute_auroc(d_k2, d_k3_all),
        "auroc_k3prem_vs_k3cont": compute_auroc(d_k3_prem, d_k3_cont),
        "pct_k2_below_k3prem_median": round(float(100.0 * np.mean(np.asarray(d_k2) <= np.median(d_k3_prem))), 2) if (d_k2 and d_k3_prem) else None,
        "pct_k3prem_above_k2_q25": round(float(100.0 * np.mean(np.asarray(d_k3_prem) >= np.percentile(d_k2, 25))), 2) if (d_k2 and d_k3_prem) else None,
    }


@torch.inference_mode()
def run_stop_penalty_pareto(
    model: Any,
    tokenizer: Any,
    splits: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]],
    schema: Dict[str, Any],
    device: torch.device,
    supports_ltk: bool,
    betas: Sequence[float] = (0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -12.0, -14.0),
) -> Dict[str, Any]:
    """Batched intent-array decoding with closing-bracket bias beta across ID & OOD splits."""
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    allowed = set(schema["intents"])
    out: Dict[str, Any] = {}

    # Pre-encode fixed slots prefixes once per split (end cleanly at ',"intents":' so BPE emits '":["' intact!)
    encoded_splits: Dict[str, List[Tuple[Dict[str, Any], List[int], int]]] = {}
    for sname, (rows, vg_preds) in splits.items():
        enc = []
        for r in rows:
            uid = r["id"]
            pstr = format_slots_first_prompt(tokenizer, r["tokens"])
            slots_canon = factorized_slots_first_target({"tokens": list(r["tokens"]), "slots": list(vg_preds[uid]["slots"]), "intents": []})
            # Strip '":[]}' -> ends cleanly at ',"intents' (exact BPE boundary before '":["'!)
            spref_clean = slots_canon[:-5]
            p_ids = tokenizer.encode(pstr, add_special_tokens=False)
            full_ids = tokenizer.encode(pstr + spref_clean, add_special_tokens=False)
            enc.append((r, full_ids, len(p_ids)))
        enc.sort(key=lambda x: len(x[1]), reverse=True)
        encoded_splits[sname] = enc

    for beta in betas:
        bkey = f"beta_{beta:g}"
        out[bkey] = {}
        for sname, enc in encoded_splits.items():
            preds_i: Dict[str, List[str]] = {}
            for st in range(0, len(enc), 48):
                ch = enc[st:st + 48]
                mp = len(ch[0][1])
                in_ids = torch.full((len(ch), mp), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(ch), mp), dtype=torch.long, device=device)
                plens = []
                for bi, (_, fids, plen) in enumerate(ch):
                    pad_off = mp - len(fids)
                    in_ids[bi, pad_off:] = torch.tensor(fids, dtype=torch.long, device=device)
                    attn[bi, pad_off:] = 1
                    plens.append(pad_off + plen)
                proc = ClosingBracketBiasProcessor(tokenizer, prompt_lens=plens, beta=beta)
                kw: Dict[str, Any] = dict(
                    input_ids=in_ids,
                    attention_mask=attn,
                    max_new_tokens=64,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    logits_processor=LogitsProcessorList([proc]),
                    use_cache=True,
                )
                if supports_ltk:
                    kw["logits_to_keep"] = 1
                gen = model.generate(**kw)
                for bi, (r, fids, plen) in enumerate(ch):
                    nt = gen[bi, plens[bi]:].detach().cpu().tolist()
                    if eos_id in nt:
                        nt = nt[:nt.index(eos_id)]
                    raw = tokenizer.decode(nt, skip_special_tokens=True).strip()
                    pred, err = parse_factorized(raw, r["tokens"], schema, allow_empty_intents=False)
                    if err is None and pred is not None:
                        preds_i[r["id"]] = sorted(set(pred["intents"]))
                    else:
                        # Fallback JSON intent extraction
                        got = []
                        try:
                            j0 = raw.rfind('"intents":[')
                            if j0 != -1:
                                sub = raw[j0 + len('"intents":['):]
                                j1 = sub.find("]")
                                arr = json.loads("[" + (sub[:j1] if j1 != -1 else sub) + "]")
                                got = sorted({x for x in arr if isinstance(x, str) and x in allowed})
                        except Exception:
                            pass
                        preds_i[r["id"]] = got
            rows, vg_preds = splits[sname]
            # Metrics
            n = len(rows)
            ia = round(100.0 * sum(int(set(preds_i[r["id"]]) == set(r["intents"])) for r in rows) / max(1, n), 2)
            over = round(100.0 * sum(int(len(preds_i[r["id"]]) > len(set(r["intents"]))) for r in rows) / max(1, n), 2)
            under = round(100.0 * sum(int(len(preds_i[r["id"]]) < len(set(r["intents"]))) for r in rows) / max(1, n), 2)
            res_s: Dict[str, Any] = {"IA": ia, "over_pct": over, "under_pct": under}
            if sname in ("dev", "test"):
                comb = {r["id"]: {"intents": preds_i[r["id"]], "slots": vg_preds[r["id"]]["slots"]} for r in rows}
                res_s["OA"] = round(compute_slu_metrics(rows, comb)["OA"], 2)
            else:
                k2 = [r for r in rows if len(set(r["intents"])) == 2]
                k3 = [r for r in rows if len(set(r["intents"])) == 3]
                res_s["K2_IA"] = round(100.0 * sum(int(set(preds_i[r["id"]]) == set(r["intents"])) for r in k2) / max(1, len(k2)), 2)
                res_s["K2_over_pct"] = round(100.0 * sum(int(len(preds_i[r["id"]]) > 2) for r in k2) / max(1, len(k2)), 2)
                res_s["K3_IA"] = round(100.0 * sum(int(set(preds_i[r["id"]]) == set(r["intents"])) for r in k3) / max(1, len(k3)), 2)
                res_s["K3_under_pct"] = round(100.0 * sum(int(len(preds_i[r["id"]]) < 3) for r in k3) / max(1, len(k3)), 2)
            out[bkey][sname] = res_s
        print(f"  [StopPenalty {bkey}] {out[bkey]}", flush=True)
    return out


@torch.inference_mode()
def extract_view_g_utterance_features(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    device: torch.device,
) -> np.ndarray:
    """Extract [mean_pool, last_token] hidden state from frozen View G right at prompt end (zero View D!)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    pad_id = tokenizer.pad_token_id
    enc = [(i, tokenizer.encode(format_slots_first_prompt(tokenizer, r["tokens"]), add_special_tokens=False)) for i, r in enumerate(rows)]
    enc.sort(key=lambda x: len(x[1]), reverse=True)
    feats: List[Optional[np.ndarray]] = [None] * len(rows)
    for st in range(0, len(enc), 48):
        ch = enc[st:st + 48]
        ml = len(ch[0][1])
        in_ids = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
        lens = []
        for bi, (_, pids) in enumerate(ch):
            in_ids[bi, :len(pids)] = torch.tensor(pids, dtype=torch.long, device=device)
            attn[bi, :len(pids)] = 1
            lens.append(len(pids))
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            h = base.model(input_ids=in_ids, attention_mask=attn, use_cache=False).last_hidden_state.float()
        # Only pool over the last 32 prompt tokens (contains the utterance itself) + final prompt token
        for bi, (orig_i, _) in enumerate(ch):
            L = lens[bi]
            # utterance lives near end of prompt before assistant header; pool full prompt mean + last token
            m_vec = h[bi, :L, :].mean(dim=0)
            l_vec = h[bi, L - 1, :]
            feats[orig_i] = torch.cat([m_vec, l_vec], dim=0).cpu().numpy().astype(np.float32)
    return np.stack([f for f in feats if f is not None], axis=0)


def fit_and_predict_count_heads(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_evals: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Train Linear & 2-Layer MLP Count Heads (standard CE & class-balanced CE) on frozen View G features."""
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-5
    Xn_tr = torch.tensor((X_tr - mean) / std, dtype=torch.float32, device=device)
    yn_tr = torch.tensor(y_tr, dtype=torch.long, device=device)
    Xn_dev = torch.tensor((X_dev - mean) / std, dtype=torch.float32, device=device)
    yn_dev = torch.tensor(y_dev, dtype=torch.long, device=device)
    Xn_evals = {k: torch.tensor((v - mean) / std, dtype=torch.float32, device=device) for k, v in X_evals.items()}

    n_classes = int(max(y_tr.max(), y_dev.max())) + 1
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    inv_w = torch.tensor(counts.sum() / np.maximum(1.0, counts * n_classes), dtype=torch.float32, device=device)

    results: Dict[str, Dict[str, Any]] = {}
    for arch in ("linear", "mlp"):
        for weight_mode in ("standard", "balanced"):
            name = f"{arch}_{weight_mode}"
            torch.manual_seed(42)
            if arch == "linear":
                clf: nn.Module = nn.Linear(Xn_tr.size(1), n_classes).to(device)
            else:
                clf = nn.Sequential(
                    nn.Linear(Xn_tr.size(1), 256),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(256, n_classes),
                ).to(device)
            opt = torch.optim.AdamW(clf.parameters(), lr=1e-3 if arch == "mlp" else 3e-3, weight_decay=1e-2)
            ce_w = inv_w if weight_mode == "balanced" else None
            best_dev_acc = -1.0
            best_state = None
            bs = 256
            for ep in range(25):
                clf.train()
                perm = torch.randperm(Xn_tr.size(0), device=device)
                for st in range(0, Xn_tr.size(0), bs):
                    idx = perm[st:st + bs]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(clf(Xn_tr[idx]), yn_tr[idx], weight=ce_w)
                    loss.backward()
                    opt.step()
                clf.eval()
                with torch.inference_mode():
                    dev_pred = clf(Xn_dev).argmax(dim=-1)
                    dev_acc = float((dev_pred == yn_dev).float().mean().item())
                    if dev_acc > best_dev_acc:
                        best_dev_acc = dev_acc
                        best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
            assert best_state is not None
            clf.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            clf.eval()
            preds_out: Dict[str, List[int]] = {}
            with torch.inference_mode():
                preds_out["dev"] = (clf(Xn_dev).argmax(dim=-1).cpu().numpy() + 1).tolist()
                for ek, Xt in Xn_evals.items():
                    preds_out[ek] = (clf(Xt).argmax(dim=-1).cpu().numpy() + 1).tolist()
            results[name] = {
                "dev_count_acc_pct": round(100.0 * best_dev_acc, 2),
                "preds": preds_out,
            }
    return results


@torch.inference_mode()
def evaluate_count_head_decoding(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    vg_preds: Dict[str, Dict[str, Any]],
    k_preds: Sequence[int],
    schema: Dict[str, Any],
    device: torch.device,
    supports_ltk: bool,
    decode_cache: Dict[Tuple[str, int], List[str]],
    eval_slots: bool,
) -> Dict[str, Any]:
    pred_map: Dict[str, Dict[str, Any]] = {}
    redecoded = 0
    for r, khat in zip(rows, k_preds):
        uid = r["id"]
        cur = vg_preds[uid]
        khat = int(khat)
        if len(set(cur["intents"])) == khat:
            intents = sorted(set(cur["intents"]))
        else:
            key = (uid, khat)
            if key not in decode_cache:
                redecoded += 1
                dec = decode_exact_k_one(model, tokenizer, r["tokens"], cur["slots"], khat, schema, device, supports_ltk)
                decode_cache[key] = dec if dec is not None else sorted(set(cur["intents"]))
            intents = decode_cache[key]
        pred_map[uid] = {"intents": intents, "slots": cur["slots"]}

    n = len(rows)
    count_acc = round(100.0 * sum(int(int(kh) == len(set(r["intents"]))) for r, kh in zip(rows, k_preds)) / max(1, n), 2)
    ia = round(100.0 * sum(int(set(pred_map[r["id"]]["intents"]) == set(r["intents"])) for r in rows) / max(1, n), 2)
    over = round(100.0 * sum(int(len(pred_map[r["id"]]["intents"]) > len(set(r["intents"]))) for r in rows) / max(1, n), 2)
    res: Dict[str, Any] = {"count_acc": count_acc, "IA": ia, "over_pct": over, "redecoded": redecoded}
    if eval_slots:
        res["OA"] = round(compute_slu_metrics(rows, pred_map)["OA"], 2)
    else:
        k2 = [r for r in rows if len(set(r["intents"])) == 2]
        k3 = [r for r in rows if len(set(r["intents"])) == 3]
        res["K2_count_acc"] = round(100.0 * sum(int(int(kh) == 2) for r, kh in zip(rows, k_preds) if len(set(r["intents"])) == 2) / max(1, len(k2)), 2)
        res["K3_count_acc"] = round(100.0 * sum(int(int(kh) == 3) for r, kh in zip(rows, k_preds) if len(set(r["intents"])) == 3) / max(1, len(k3)), 2)
        res["K2_IA"] = round(100.0 * sum(int(set(pred_map[r["id"]]["intents"]) == set(r["intents"])) for r in k2) / max(1, len(k2)), 2)
        res["K3_IA"] = round(100.0 * sum(int(set(pred_map[r["id"]]["intents"]) == set(r["intents"])) for r in k3) / max(1, len(k3)), 2)
    return res


@torch.inference_mode()
def evaluate_intents_first_delta_stop(
    base: Any,
    tokenizer: Any,
    iv_zo_rows: Sequence[Dict[str, Any]],
    schema: Dict[str, Any],
    device: torch.device,
    supports_ltk: bool,
) -> Dict[str, Any]:
    """Compute exact log-space Delta_stop = log P(STOP) - log P(CONT) on Intents-First checkpoint."""
    ckpt = OUT_DIR / "cross_format_intents_first" / "lora_g"
    peft_m = PeftModel.from_pretrained(base, str(ckpt), is_trainable=False).to(device).eval()
    sys_prompt = (
        "Identify every intent and slot using the dataset's label names. "
        "Return only a JSON object with keys intents and slots, in that order. "
        "intents is a list of distinct intent labels. "
        "slots is a list of [text,occurrence,entity,role] records in left-to-right source order. "
        "Copy text exactly from the utterance. occurrence is the ONE-BASED index of that exact "
        "contiguous word sequence, counting all occurrences from left to right including unlabeled ones. "
        "Use 1 for unique text. No duplicate or overlapping slots. No explanations. "
        "entity is the final component of the slot label; role is its preceding prefix, without the final dot. "
        "Use an empty string for a label with no prefix. Only use entity and role pairs from the dataset labels."
    )
    def fmt_if(toks: Sequence[str]) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Utterance: {' '.join(toks)}"}],
            tokenize=False, add_generation_prompt=True,
        )

    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    allowed = set(schema["intents"])
    greedy: Dict[str, Tuple[List[str], str]] = {}
    enc = [(r["id"], r["tokens"], tokenizer.encode(fmt_if(r["tokens"]), add_special_tokens=False)) for r in iv_zo_rows]
    enc.sort(key=lambda x: len(x[2]), reverse=True)
    for st in range(0, len(enc), 48):
        ch = enc[st:st + 48]
        mp = len(ch[0][2])
        in_ids = torch.full((len(ch), mp), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(ch), mp), dtype=torch.long, device=device)
        for bi, (_, _, pids) in enumerate(ch):
            in_ids[bi, mp - len(pids):] = torch.tensor(pids, dtype=torch.long, device=device)
            attn[bi, mp - len(pids):] = 1
        kw = dict(input_ids=in_ids, attention_mask=attn, max_new_tokens=72, do_sample=False, temperature=None, top_p=None, pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True)
        if supports_ltk: kw["logits_to_keep"] = 1
        gen = peft_m.generate(**kw)
        for bi, (uid, _, _) in enumerate(ch):
            nt = gen[bi, mp:].detach().cpu().tolist()
            if eos_id in nt: nt = nt[:nt.index(eos_id)]
            raw = tokenizer.decode(nt, skip_special_tokens=True).strip()
            preds = []
            try:
                i0 = raw.find("["); i1 = raw.find("]", i0)
                if i0 != -1 and i1 != -1:
                    preds = sorted({x for x in json.loads(raw[i0:i1 + 1]) if isinstance(x, str) and x in allowed})
            except Exception:
                pass
            greedy[uid] = (preds, raw)

    # Check exact prefix style produced by model (compact vs spaced) and intact BPE boundary before closing quote!
    sample_raw = next((raw for _, raw in greedy.values() if raw.startswith("{")), "")
    _ensure_prefix_tables(tokenizer)
    id_bytes = tokenizer._comppoe_id_bytes
    is_spaced = '": [' in sample_raw
    if is_spaced:
        stop_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b'"]')], dtype=torch.long, device=device)
        cont_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b'", "') or b.startswith(b'",')], dtype=torch.long, device=device)
    else:
        stop_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b'"]')], dtype=torch.long, device=device)
        cont_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b'","')], dtype=torch.long, device=device)

    groups: Dict[str, List[Tuple[Dict[str, Any], List[str]]]] = {"k2_correct_stop": [], "k3_premature_stop": [], "k3_correct_continue": []}
    for r in iv_zo_rows:
        gold = set(r["intents"])
        pred, raw = greedy[r["id"]]
        ps = set(pred)
        if len(gold) == 2 and ps == gold:
            groups["k2_correct_stop"].append((r, pred))
        elif len(gold) == 3 and len(pred) == 2 and ps.issubset(gold):
            groups["k3_premature_stop"].append((r, pred))
        elif len(gold) == 3 and ps == gold:
            groups["k3_correct_continue"].append((r, pred[:2]))

    def score_if(items: List[Tuple[Dict[str, Any], List[str]]]) -> List[float]:
        deltas = []
        for r, first2 in items:
            _, raw = greedy[r["id"]]
            if '": [' in raw:
                pstr = fmt_if(r["tokens"]) + '{"intents": [' + ", ".join(json.dumps(x, ensure_ascii=False) for x in first2)[:-1]
            else:
                pstr = fmt_if(r["tokens"]) + '{"intents":[' + ",".join(json.dumps(x, ensure_ascii=False) for x in first2)[:-1]
            pids = tokenizer.encode(pstr, add_special_tokens=False)
            in_t = torch.tensor([pids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = peft_m.get_base_model().model(input_ids=in_t, use_cache=False).last_hidden_state[:, -1, :]
                logp = F.log_softmax(peft_m.get_base_model().lm_head(h).float()[0], dim=-1)
            lp_s = float(torch.logsumexp(logp[stop_tids], dim=0).item())
            lp_c = float(torch.logsumexp(logp[cont_tids], dim=0).item())
            deltas.append(lp_s - lp_c)
        return deltas

    d_k2 = score_if(groups["k2_correct_stop"])
    d_k3p = score_if(groups["k3_premature_stop"])
    d_k3c = score_if(groups["k3_correct_continue"])
    base = peft_m.unload()
    del peft_m
    gc.collect(); torch.cuda.empty_cache()
    return {
        "sample_raw": sample_raw[:80],
        "k2_correct_stop": summarize_dist(d_k2),
        "k3_premature_stop": summarize_dist(d_k3p),
        "k3_correct_continue": summarize_dist(d_k3c),
        "auroc_k2stop_vs_k3prem": compute_auroc(d_k2, d_k3p),
    }, base


@torch.inference_mode()
def compute_blendsnips_stop_debiased_poe(
    base: Any,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute BlendSNIPS Stop-Debiased PoE to fill Table 3b dashes (pure inference, ~20 sec)."""
    from comppoe.view_d import build_and_load_view_d_heads, predict_view_d
    from comppoe.poe_fusion import score_view_d_intents, teacher_force_view_g

    _, eval_splits, schema = load_benchmark_splits(REPO_ROOT / "datasets", "mixsnips")
    b_rows = eval_splits["blendx_ood"][0]
    zo_rows = [r for r in b_rows if not r.get("overlap_any", False)]

    vd_dir = OUT_DIR / "mixsnips_0x_vd_crf_s42"
    vg_dir = Path("/content/drive/MyDrive/thesis_work/a100_final_backups/acl_ablations_a100/mixsnips_0x_slots_first_vg")
    vg_cache = json.loads(
        Path("/content/drive/MyDrive/thesis_work/a100_final_backups/simple_crf_a100/llama31_mixsnips_0x_crf_s42_vg_preds.json")
        .read_text(encoding="utf-8")
    )["preds"]["blendx_ood"]

    heads_d = build_and_load_view_d_heads(base, tokenizer, schema, device=device, heads_path=vd_dir / "context_heads.pt", head_type="crf")
    peft_m = PeftModel.from_pretrained(base, str(vd_dir / "lora_d"), adapter_name="view_d", is_trainable=False)
    peft_m.load_adapter(str(vg_dir / "lora_g"), adapter_name="view_g", is_trainable=False)
    peft_m = peft_m.to(device).eval(); heads_d.eval()

    vd_preds, _ = predict_view_d(peft_m, heads_d, tokenizer, zo_rows, schema, device=device, adapter_name="view_d", batch_size=32)

    peft_m.set_adapter("view_g")
    _ensure_prefix_tables(tokenizer)
    id_bytes = tokenizer._comppoe_id_bytes
    stop_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b"]")], dtype=torch.long, device=device)
    cont_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b",")], dtype=torch.long, device=device)
    bm = peft_m.get_base_model()

    def stop_gate_logp(tokens: Sequence[str], slots: Sequence[Any], intents: Sequence[str]) -> float:
        pstr = format_slots_first_prompt(tokenizer, tokens)
        spref = factorized_slots_first_target({"tokens": list(tokens), "slots": list(slots), "intents": []})[:-2]
        s_ints = sorted(set(intents))
        tot = 0.0
        for t in range(1, len(s_ints) + 1):
            pref = pstr + spref + ",".join(json.dumps(x, ensure_ascii=False) for x in s_ints[:t])
            pids = tokenizer.encode(pref, add_special_tokens=False)
            in_t = torch.tensor([pids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = bm.model(input_ids=in_t, use_cache=False).last_hidden_state[:, -1, :]
                logp = F.log_softmax(bm.lm_head(h).float()[0], dim=-1)
            lp_s = float(torch.logsumexp(logp[stop_tids], dim=0).item())
            lp_c = float(torch.logsumexp(logp[cont_tids], dim=0).item())
            denom = math.log(math.exp(lp_s - max(lp_s, lp_c)) + math.exp(lp_c - max(lp_s, lp_c))) + max(lp_s, lp_c)
            tot += (lp_c - denom) if t < len(s_ints) else (lp_s - denom)
        return tot

    # Cross-score disputes only
    intent_to_idx = {k: i for i, k in enumerate(sorted(schema["intents"]))}
    poe2_i: Dict[str, List[str]] = {}
    deb_i: Dict[str, List[str]] = {}
    dispute_rows = []
    for r in zo_rows:
        uid = r["id"]
        di = sorted(set(vd_preds[uid]["intents"]))
        gi = sorted(set(vg_cache[uid]["intents"]))
        if di == gi:
            poe2_i[uid] = di
            deb_i[uid] = di
        else:
            dispute_rows.append((r, di, gi))

    # Batch teacher force View G for disputes
    tf_items = []
    for r, di, gi in dispute_rows:
        uid = r["id"]
        ds = vd_preds[uid]["slots"]
        gs = vg_cache[uid]["slots"]
        for sn, sv in (("D", ds), ("G", gs)):
            for inn, inv in (("D", di), ("G", gi)):
                tf_items.append((uid, sn, inn, r["tokens"], sv, inv))
    tf_queries = [(it[3], it[4], it[5]) for it in tf_items]
    tf_scores = teacher_force_view_g(peft_m, tokenizer, tf_queries, device=device, batch_size=32, adapter_name="view_g")
    tf_map: Dict[Tuple[str, str, str], float] = {}
    for i, it in enumerate(tf_items):
        tf_map[(it[0], it[1], it[2])] = float(tf_scores[i][1])

    for r, di, gi in dispute_rows:
        uid = r["id"]
        logits_d = np.asarray(vd_preds[uid]["intent_logits"], dtype=np.float64)
        dd = score_view_d_intents(logits_d, di, intent_to_idx)
        dg = score_view_d_intents(logits_d, gi, intent_to_idx)
        gd = 0.5 * (tf_map[(uid, "D", "D")] + tf_map[(uid, "G", "D")])
        gg = 0.5 * (tf_map[(uid, "D", "G")] + tf_map[(uid, "G", "G")])
        poe2_i[uid] = di if (dd + gd >= dg + gg) else gi
        if set(gi).issubset(set(di)) and len(gi) < len(di):
            gs = vg_cache[uid]["slots"]
            ds = vd_preds[uid]["slots"]
            sg_d = 0.5 * (stop_gate_logp(r["tokens"], ds, di) + stop_gate_logp(r["tokens"], gs, di))
            sg_g = 0.5 * (stop_gate_logp(r["tokens"], ds, gi) + stop_gate_logp(r["tokens"], gs, gi))
            gd_deb = gd - sg_d
            gg_deb = gg - sg_g
            deb_i[uid] = di if (dd + gd_deb >= dg + gg_deb) else gi
        else:
            deb_i[uid] = poe2_i[uid]

    def ia_of(rs, mp):
        return round(100.0 * sum(int(set(mp[r["id"]]) == set(r["intents"])) for r in rs) / max(1, len(rs)), 2)

    k2 = [r for r in zo_rows if len(set(r["intents"])) == 2]
    k3 = [r for r in zo_rows if len(set(r["intents"])) == 3]
    out = {
        "n_zo": len(zo_rows),
        "n_k3": len(k3),
        "poe2_zo": ia_of(zo_rows, poe2_i),
        "poe2_k3": ia_of(k3, poe2_i),
        "stop_debiased_zo": ia_of(zo_rows, deb_i),
        "stop_debiased_k2": ia_of(k2, deb_i),
        "stop_debiased_k3": ia_of(k3, deb_i),
    }
    base = peft_m.unload()
    del peft_m, heads_d
    gc.collect(); torch.cuda.empty_cache()
    return out, base


@torch.inference_mode()
def run_nlupp_granular_audit(base: Any, tokenizer: Any, device: torch.device, supports_ltk: bool) -> Dict[str, Any]:
    """Compute exact NLU++ Multi OA, K=0/1/2/3/4+ breakdown, trigger rate, and Full vs w/o Verify McNemar."""
    backup_dir = Path("/content/drive/MyDrive/thesis_work/a100_final_backups/simple_crf_a100")
    methods = ["ViewD", "ViewG", "CompPoE_2", "Direct_G_at_ID", "CompPoE_Verify"]
    pooled_rows: List[Dict[str, Any]] = []
    pooled_preds: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in methods}
    tot_trig = 0
    tot_cons = 0
    tot_cons_ok = 0

    for fold in range(5):
        _, _, schema = load_nlupp_fold(REPO_ROOT / "datasets", fold)
        records = json.loads((backup_dir / f"llama31_nlupp_fold{fold}_crf.json").read_text(encoding="utf-8"))["records"]
        vg_dir = backup_dir / f"llama31_nlupp_vg_f{fold}"
        inc_list = bool(json.loads((vg_dir / "train_manifest.json").read_text(encoding="utf-8")).get("include_intent_list", True))
        intent_list = sorted(schema["intents"]) if inc_list else None
        peft_m = PeftModel.from_pretrained(base, str(vg_dir / "lora_g"), is_trainable=False).to(device).eval()

        for rec in records:
            uid = f"f{fold}_{rec['id']}"
            row = {"id": uid, "tokens": rec["tokens"], "intents": rec["gold_intents"], "slots": rec["gold_slots"]}
            pooled_rows.append(row)
            di = sorted(set(rec["d_intents"])); gi = sorted(set(rec["g_intents"]))
            ds = [list(x) for x in rec["d_slots"]]; gs = [list(x) for x in rec["g_slots"]]
            if not rec["int_dispute"]:
                p2_i = di
            else:
                sc = rec["int_scores"]
                p2_i = di if ((sc["d_lp_D"] + _view_g_intent_score(sc, "D")) >= (sc["d_lp_G"] + _view_g_intent_score(sc, "G"))) else gi
            if not rec["slot_dispute"]:
                p2_s = ds
            else:
                ws = rec["whole_slot_scores"]
                p2_s = ds if ((ws["d_lp_D"] + ws["g_lp_D"]) >= (ws["d_lp_G"] + ws["g_lp_G"])) else gs

            pooled_preds["ViewD"][uid] = {"intents": di, "slots": ds}
            pooled_preds["ViewG"][uid] = {"intents": gi, "slots": gs}
            pooled_preds["CompPoE_2"][uid] = {"intents": p2_i, "slots": p2_s}

            if len(di) != len(gi):
                dec = decode_exact_k_one(peft_m, tokenizer, rec["tokens"], gs, len(di), schema, device, supports_ltk, intent_list=intent_list)
                gk = dec if dec is not None else gi
            else:
                gk = gi
            pooled_preds["Direct_G_at_ID"][uid] = {"intents": gk, "slots": p2_s}

            if set(gi).issubset(set(di)) and len(gi) < len(di):
                tot_trig += 1
                if set(gk) == set(di):
                    tot_cons += 1
                    if set(di) == set(rec["gold_intents"]):
                        tot_cons_ok += 1
                    ver_i = di
                else:
                    ver_i = p2_i
            else:
                ver_i = p2_i
            pooled_preds["CompPoE_Verify"][uid] = {"intents": ver_i, "slots": p2_s}
        base = peft_m.unload()
        del peft_m
        gc.collect(); torch.cuda.empty_cache()

    # Compute overall, Multi (K>=2), and per-K (0, 1, 2, 3, 4+)
    def bucket_metrics(rs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {m: {k: round(v, 2) for k, v in compute_slu_metrics(rs, pooled_preds[m]).items()} for m in methods}

    multi_rows = [r for r in pooled_rows if len(set(r["intents"])) >= 2]
    by_k: Dict[str, Any] = {}
    for k_lbl, pred_fn in [
        ("K=0", lambda k: k == 0),
        ("K=1", lambda k: k == 1),
        ("K=2", lambda k: k == 2),
        ("K=3", lambda k: k == 3),
        ("K>=4", lambda k: k >= 4),
    ]:
        sub = [r for r in pooled_rows if pred_fn(len(set(r["intents"])))]
        by_k[k_lbl] = {"n": len(sub), "metrics": bucket_metrics(sub)}

    def exact_vec(m: str) -> List[int]:
        return [
            int(
                set(pooled_preds[m][r["id"]]["intents"]) == set(r["intents"])
                and sorted(pooled_preds[m][r["id"]]["slots"]) == sorted([[int(a), int(b), str(k)] for a, b, k in r["slots"]])
            )
            for r in pooled_rows
        ]

    v_ver = exact_vec("CompPoE_Verify")
    v_p2 = exact_vec("CompPoE_2")
    v_vd = exact_vec("ViewD")
    v_vg = exact_vec("ViewG")
    v_dir = exact_vec("Direct_G_at_ID")
    return {
        "n_total": len(pooled_rows),
        "n_multi": len(multi_rows),
        "subset_triggers": tot_trig,
        "trigger_rate_pct": round(100.0 * tot_trig / len(pooled_rows), 2),
        "consensus_hits": tot_cons,
        "consensus_correct": tot_cons_ok,
        "consensus_precision_pct": round(100.0 * tot_cons_ok / max(1, tot_cons), 2),
        "overall": bucket_metrics(pooled_rows),
        "multi_ge2": bucket_metrics(multi_rows),
        "by_k": by_k,
        "mcnemar_verify_vs_poe2": mcnemar_exact(v_ver, v_p2),
        "mcnemar_verify_vs_viewd": mcnemar_exact(v_ver, v_vd),
        "mcnemar_verify_vs_viewg": mcnemar_exact(v_ver, v_vg),
        "mcnemar_verify_vs_direct": mcnemar_exact(v_ver, v_dir),
    }, base


def run_causal_k_prior_intervention(
    train_rows: Sequence[Dict[str, Any]],
    eval_splits: Dict[str, Any],
    schema: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Causal Training-Prior Intervention: 10% vs 27% (natural) vs 50% K=3 at IDENTICAL 400 optimizer steps!"""
    by_k: Dict[int, List[Dict[str, Any]]] = {1: [], 2: [], 3: []}
    for r in train_rows:
        k = len(set(r["intents"]))
        if k in by_k:
            by_k[k].append(r)
    print(f"MixATIS Train K counts: K=1:{len(by_k[1])}, K=2:{len(by_k[2])}, K=3:{len(by_k[3])}", flush=True)

    N_TOTAL = 12800  # Exact 400 optimizer steps at global_batch_size=32!
    priors = {
        "low_10pct_k3": {1: 2304, 2: 9216, 3: 1280},     # 18% K1, 72% K2, 10% K3
        "nat_27pct_k3": {1: 1805, 2: 7501, 3: 3494},     # 14.1% K1, 58.6% K2, 27.3% K3
        "high_50pct_k3": {1: 1280, 2: 5120, 3: 6400},    # 10% K1, 40% K2, 50% K3
    }

    test_rows = eval_splits["test"][0]
    b_rows = eval_splits["blendx_ood"][0]
    allowed_i = set(schema["intents"])
    iv_zo = [r for r in b_rows if (not r.get("overlap_any", False)) and set(r["intents"]).issubset(allowed_i)]
    k2_rows = [r for r in iv_zo if len(set(r["intents"])) == 2]
    k3_rows = [r for r in iv_zo if len(set(r["intents"])) == 3]
    intents_vocab = sorted(schema["intents"])

    out: Dict[str, Any] = {}
    for pname, counts in priors.items():
        print(f"\n=== Causal Prior Arm: {pname} ({counts}) ===", flush=True)
        rng = random.Random(42)
        sampled: List[Dict[str, Any]] = []
        for k_val, cnt in counts.items():
            pool = list(by_k[k_val])
            while len([x for x in sampled if len(set(x["intents"])) == k_val]) < cnt:
                rng.shuffle(pool)
                need = cnt - len([x for x in sampled if len(set(x["intents"])) == k_val])
                for j, item in enumerate(pool[:need]):
                    cp = dict(item)
                    cp["id"] = f"{pname}_k{k_val}_{len(sampled)}"
                    sampled.append(cp)
        rng.shuffle(sampled)

        arm_dir = OUT_DIR / "causal_k_prior" / pname
        if not (arm_dir / "lora_g" / "adapter_config.json").exists():
            train_view_g(
                model_name_or_path=MODEL_PATH,
                train_rows=sampled,
                dev_rows=None,
                schema=schema,
                output_dir=arm_dir,
                device=device,
                seed=42,
                epochs=1,
                max_steps=400,
                lr=2e-4,
                global_batch_size=32,
                micro_batch_size=8,
                max_tokens_per_microbatch=2200,
                augment=False,
                include_intent_list=False,
                gradient_checkpointing=False,
                log_every=100,
            )
            gc.collect(); torch.cuda.empty_cache()

        # Evaluate arm on MixATIS Test & BlendATIS IV-ZO
        tokenizer = load_tokenizer(MODEL_PATH)
        base = load_base_causal_lm(MODEL_PATH, gradient_checkpointing=False, dtype=torch.bfloat16)
        peft_m = PeftModel.from_pretrained(base, str(arm_dir / "lora_g"), is_trainable=False).to(device).eval()
        supports_ltk = "logits_to_keep" in inspect.signature(peft_m.get_base_model().forward).parameters

        test_preds, _ = generate_view_g(peft_m, tokenizer, test_rows, schema, device=device, batch_size=48, intent_only=False, use_constrained_fallback=True)
        b_preds, _ = generate_view_g(peft_m, tokenizer, iv_zo, schema, device=device, batch_size=48, intent_only=True, use_constrained_fallback=True)

        test_m = compute_slu_metrics(test_rows, test_preds)
        test_over = round(100.0 * sum(int(len(set(test_preds[r["id"]]["intents"])) > len(set(r["intents"]))) for r in test_rows) / len(test_rows), 2)
        k2_ia = round(100.0 * sum(int(set(b_preds[r["id"]]["intents"]) == set(r["intents"])) for r in k2_rows) / len(k2_rows), 2)
        k2_over = round(100.0 * sum(int(len(set(b_preds[r["id"]]["intents"])) > 2) for r in k2_rows) / len(k2_rows), 2)
        k3_ia = round(100.0 * sum(int(set(b_preds[r["id"]]["intents"]) == set(r["intents"])) for r in k3_rows) / len(k3_rows), 2)
        k3_err = [r for r in k3_rows if set(b_preds[r["id"]]["intents"]) != set(r["intents"])]
        k3_prem = [r for r in k3_err if len(set(b_preds[r["id"]]["intents"])) == 2 and set(b_preds[r["id"]]["intents"]).issubset(set(r["intents"]))]
        prem_share = round(100.0 * len(k3_prem) / max(1, len(k3_err)), 2)

        # Delta_stop distribution
        dstop = measure_delta_stop_groups(peft_m, tokenizer, iv_zo, b_preds, schema, device)

        # Pre-stop Top-1 / Top-3 / MRR on k3_prem
        bm = peft_m.get_base_model()
        pad_id = tokenizer.pad_token_id
        top1_h, top3_h, mrr_l = [], [], []
        with torch.inference_mode():
            for r in k3_prem:
                uid = r["id"]
                pr = set(b_preds[uid]["intents"])
                miss = next(iter(set(r["intents"]) - pr))
                pstr = format_slots_first_prompt(tokenizer, r["tokens"])
                spref = factorized_slots_first_target({"tokens": list(r["tokens"]), "slots": list(b_preds[uid]["slots"]), "intents": []})[:-2]
                pref = pstr + spref + ",".join(json.dumps(x, ensure_ascii=False) for x in sorted(pr))
                pids = tokenizer.encode(pref, add_special_tokens=False)
                cands = [c for c in intents_vocab if c not in pr]
                seqs = [tokenizer.encode(pref + "," + json.dumps(c, ensure_ascii=False), add_special_tokens=False) for c in cands]
                ml = max(len(s) for s in seqs)
                bi_t = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
                ba_t = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                for bi, s in enumerate(seqs):
                    bi_t[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=device); ba_t[bi, :len(s)] = 1
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    bh = bm.model(input_ids=bi_t, attention_mask=ba_t, use_cache=False).last_hidden_state
                sc = []
                for bi, s in enumerate(seqs):
                    ah = bh[bi, len(pids) - 1:len(s) - 1, :]
                    ay = torch.tensor(s[len(pids):], dtype=torch.long, device=device)
                    lp = float((-F.cross_entropy(bm.lm_head(ah).float(), ay, reduction="sum")).item())
                    sc.append((lp, cands[bi]))
                sc.sort(reverse=True)
                rk = [c for _, c in sc].index(miss) + 1
                top1_h.append(int(rk == 1)); top3_h.append(int(rk <= 3)); mrr_l.append(1.0 / rk)

        # Oracle-K on K=3
        ora_ok = 0
        for r in k3_rows:
            uid = r["id"]
            cur = b_preds[uid]
            if len(set(cur["intents"])) == 3:
                got = sorted(set(cur["intents"]))
            else:
                dec = decode_exact_k_one(peft_m, tokenizer, r["tokens"], cur["slots"], 3, schema, device, supports_ltk)
                got = dec if dec is not None else sorted(set(cur["intents"]))
            ora_ok += int(set(got) == set(r["intents"]))
        oracle_k3 = round(100.0 * ora_ok / len(k3_rows), 2)

        out[pname] = {
            "train_counts": counts,
            "test_OA": round(test_m["OA"], 2),
            "test_IA": round(test_m["IA"], 2),
            "test_over_pct": test_over,
            "blend_iv_zo_IA": round(100.0 * sum(int(set(b_preds[r["id"]]["intents"]) == set(r["intents"])) for r in iv_zo) / len(iv_zo), 2),
            "blend_K2_IA": k2_ia,
            "blend_K2_over_pct": k2_over,
            "blend_K3_greedy_IA": k3_ia,
            "blend_K3_errors": len(k3_err),
            "blend_K3_exact2_prem": len(k3_prem),
            "blend_K3_prem_share_pct": prem_share,
            "prestop_top1_pct": round(100.0 * sum(top1_h) / max(1, len(top1_h)), 2),
            "prestop_top3_pct": round(100.0 * sum(top3_h) / max(1, len(top3_h)), 2),
            "prestop_mrr": round(float(np.mean(mrr_l)), 4) if mrr_l else 0.0,
            "oracle_K3_IA": oracle_k3,
            "delta_stop": dstop,
        }
        print(f"  [{pname}] {json.dumps(out[pname], indent=2)}", flush=True)
        del peft_m, base
        gc.collect(); torch.cuda.empty_cache()
    return out


def main() -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    results: Dict[str, Any] = {}
    if OUT_PATH.exists():
        results = json.loads(OUT_PATH.read_text(encoding="utf-8"))

    tokenizer = load_tokenizer(MODEL_PATH)
    base = load_base_causal_lm(MODEL_PATH, gradient_checkpointing=False, dtype=torch.bfloat16).to(device)
    supports_ltk = "logits_to_keep" in inspect.signature(base.forward).parameters

    # ---------------- Load MixATIS data & frozen View G ----------------
    train_atis, splits_atis, schema_atis = load_benchmark_splits(REPO_ROOT / "datasets", "mixatis")
    allowed_atis = set(schema_atis["intents"])
    iv_zo_atis = [r for r in splits_atis["blendx_ood"][0] if (not r.get("overlap_any", False)) and set(r["intents"]).issubset(allowed_atis)]
    vg_atis_dir = Path("/content/drive/MyDrive/thesis_work/a100_final_backups/acl_ablations_a100/mixatis_0x_slots_first_vg")

    # Part 1a + 1b + Part 2 (MixATIS)
    if "part1a_delta_stop_atis" not in results or "part1b_stop_penalty_pareto_atis" not in results or "part2_count_head_atis" not in results:
        print("\n=== Loading Frozen Llama MixATIS View G ===", flush=True)
        peft_g = PeftModel.from_pretrained(base, str(vg_atis_dir / "lora_g"), is_trainable=False).to(device).eval()

        # Fast-path: load cached MixATIS Slots-First View G preds (0.2s instead of 20 min!)
        vg_atis_cache_p = Path("/content/drive/MyDrive/thesis_work/a100_final_backups/acl_ablations_a100/stage3a_slots_first_vg_preds.json")
        vg_atis_raw = json.loads(vg_atis_cache_p.read_text(encoding="utf-8"))["preds"]
        vg_atis_preds: Dict[str, Dict[str, Dict[str, Any]]] = {
            "dev": vg_atis_raw["dev"],
            "test": vg_atis_raw["test"],
            "iv_zo": vg_atis_raw["blendx_ood"],
        }
        print("Loaded cached MixATIS View G preds from stage3a_slots_first_vg_preds.json!", flush=True)

        if "part1a_delta_stop_atis" not in results:
            print("\n=== Part 1a: MixATIS Non-Circular Delta_stop Distribution & AUROC ===", flush=True)
            results["part1a_delta_stop_atis"] = measure_delta_stop_groups(peft_g, tokenizer, iv_zo_atis, vg_atis_preds["iv_zo"], schema_atis, device)
            print(json.dumps(results["part1a_delta_stop_atis"], indent=2), flush=True)
            save_progress(results)

        if "part1b_stop_penalty_pareto_atis" not in results:
            print("\n=== Part 1b: Full Stop-Penalty Pareto Curve (beta=0..-8) on MixATIS & BlendATIS ===", flush=True)
            results["part1b_stop_penalty_pareto_atis"] = run_stop_penalty_pareto(
                peft_g, tokenizer,
                {
                    "dev": (splits_atis["dev"][0], vg_atis_preds["dev"]),
                    "test": (splits_atis["test"][0], vg_atis_preds["test"]),
                    "blend_iv_zo": (iv_zo_atis, vg_atis_preds["iv_zo"]),
                },
                schema_atis, device, supports_ltk,
            )
            save_progress(results)

        if "part1b_verify_latency_atis" not in results:
            print("\n=== Part 1b: Exact Verification Per-Trigger & Amortized Latency ===", flush=True)
            # Time 20 exact-K intent-only constrained decodes (k=3) on BlendATIS exact-2 premature stops
            prem2 = [r for r in iv_zo_atis if len(set(r["intents"])) == 3 and len(set(vg_atis_preds["iv_zo"][r["id"]]["intents"])) == 2][:25]
            torch.cuda.synchronize()
            lt0 = time.perf_counter()
            for r in prem2:
                decode_exact_k_one(peft_g, tokenizer, r["tokens"], vg_atis_preds["iv_zo"][r["id"]]["slots"], 3, schema_atis, device, supports_ltk)
            torch.cuda.synchronize()
            dt = time.perf_counter() - lt0
            ms_per_trig = round(1000.0 * dt / max(1, len(prem2)), 1)
            results["part1b_verify_latency_atis"] = {
                "n_timed_triggers": len(prem2),
                "ms_per_trigger": ms_per_trig,
                "amortized_ms_mixatis_test_1_33pct": round(ms_per_trig * 0.0133, 2),
                "amortized_ms_mixsnips_test_1_00pct": round(ms_per_trig * 0.0100, 2),
                "amortized_ms_blendatis_10_1pct": round(ms_per_trig * 0.101, 2),
            }
            print(results["part1b_verify_latency_atis"], flush=True)
            save_progress(results)

        if "part2_count_head_atis" not in results:
            print("\n=== Part 2: Single-View Count Head on Frozen MixATIS View G ===", flush=True)
            X_tr = extract_view_g_utterance_features(peft_g, tokenizer, train_atis, device)
            y_tr = np.asarray([min(3, max(1, len(set(r["intents"])))) - 1 for r in train_atis], dtype=np.int64)
            X_dev = extract_view_g_utterance_features(peft_g, tokenizer, splits_atis["dev"][0], device)
            y_dev = np.asarray([min(3, max(1, len(set(r["intents"])))) - 1 for r in splits_atis["dev"][0]], dtype=np.int64)
            X_te = extract_view_g_utterance_features(peft_g, tokenizer, splits_atis["test"][0], device)
            X_bl = extract_view_g_utterance_features(peft_g, tokenizer, iv_zo_atis, device)
            ch_res = fit_and_predict_count_heads(X_tr, y_tr, X_dev, y_dev, {"test": X_te, "blend_iv_zo": X_bl}, device)
            dec_cache: Dict[Tuple[str, int], List[str]] = {}
            ch_summary: Dict[str, Any] = {}
            for cname, cval in ch_res.items():
                ch_summary[cname] = {
                    "dev_count_acc": cval["dev_count_acc_pct"],
                    "test": evaluate_count_head_decoding(peft_g, tokenizer, splits_atis["test"][0], vg_atis_preds["test"], cval["preds"]["test"], schema_atis, device, supports_ltk, dec_cache, eval_slots=True),
                    "blend_iv_zo": evaluate_count_head_decoding(peft_g, tokenizer, iv_zo_atis, vg_atis_preds["iv_zo"], cval["preds"]["blend_iv_zo"], schema_atis, device, supports_ltk, dec_cache, eval_slots=False),
                }
                print(f"  [CountHead ATIS {cname}] {ch_summary[cname]}", flush=True)
            results["part2_count_head_atis"] = ch_summary
            save_progress(results)

        base = peft_g.unload()
        del peft_g
        gc.collect(); torch.cuda.empty_cache()

    # Part 1a (Intents-First exact nats)
    if "part1a_delta_stop_intents_first" not in results:
        print("\n=== Part 1a: Intents-First Exact Delta_stop Distribution ===", flush=True)
        results["part1a_delta_stop_intents_first"], base = evaluate_intents_first_delta_stop(base, tokenizer, iv_zo_atis, schema_atis, device, supports_ltk)
        print(json.dumps(results["part1a_delta_stop_intents_first"], indent=2), flush=True)
        save_progress(results)

    # Part 1a + Part 2 (MixSNIPS)
    if "part1a_delta_stop_snips" not in results or "part2_count_head_snips" not in results:
        print("\n=== Loading Frozen Llama MixSNIPS View G ===", flush=True)
        train_snips, splits_snips, schema_snips = load_benchmark_splits(REPO_ROOT / "datasets", "mixsnips")
        zo_snips = [r for r in splits_snips["blendx_ood"][0] if not r.get("overlap_any", False)]
        vg_snips_dir = Path("/content/drive/MyDrive/thesis_work/a100_final_backups/acl_ablations_a100/mixsnips_0x_slots_first_vg")
        vg_snips_cache = json.loads(
            Path("/content/drive/MyDrive/thesis_work/a100_final_backups/simple_crf_a100/llama31_mixsnips_0x_crf_s42_vg_preds.json")
            .read_text(encoding="utf-8")
        )["preds"]

        peft_gs = PeftModel.from_pretrained(base, str(vg_snips_dir / "lora_g"), is_trainable=False).to(device).eval()

        if "part1a_delta_stop_snips" not in results:
            print("\n=== Part 1a: BlendSNIPS Non-Circular Delta_stop Distribution & AUROC ===", flush=True)
            results["part1a_delta_stop_snips"] = measure_delta_stop_groups(peft_gs, tokenizer, zo_snips, vg_snips_cache["blendx_ood"], schema_snips, device)
            print(json.dumps(results["part1a_delta_stop_snips"], indent=2), flush=True)
            save_progress(results)

        if "part2_count_head_snips" not in results:
            print("\n=== Part 2: Single-View Count Head on Frozen MixSNIPS View G ===", flush=True)
            # Subsample 15,000 stratified rows from MixSNIPS train for fast 30s feature extraction (or full 39.8K ~ 65s on A100!)
            X_tr = extract_view_g_utterance_features(peft_gs, tokenizer, train_snips, device)
            y_tr = np.asarray([min(3, max(1, len(set(r["intents"])))) - 1 for r in train_snips], dtype=np.int64)
            X_dev = extract_view_g_utterance_features(peft_gs, tokenizer, splits_snips["dev"][0], device)
            y_dev = np.asarray([min(3, max(1, len(set(r["intents"])))) - 1 for r in splits_snips["dev"][0]], dtype=np.int64)
            X_te = extract_view_g_utterance_features(peft_gs, tokenizer, splits_snips["test"][0], device)
            X_bl = extract_view_g_utterance_features(peft_gs, tokenizer, zo_snips, device)
            ch_res = fit_and_predict_count_heads(X_tr, y_tr, X_dev, y_dev, {"test": X_te, "blend_zo": X_bl}, device)
            dec_cache_s: Dict[Tuple[str, int], List[str]] = {}
            ch_summary_s: Dict[str, Any] = {}
            for cname, cval in ch_res.items():
                ch_summary_s[cname] = {
                    "dev_count_acc": cval["dev_count_acc_pct"],
                    "test": evaluate_count_head_decoding(peft_gs, tokenizer, splits_snips["test"][0], vg_snips_cache["test"], cval["preds"]["test"], schema_snips, device, supports_ltk, dec_cache_s, eval_slots=True),
                    "blend_zo": evaluate_count_head_decoding(peft_gs, tokenizer, zo_snips, vg_snips_cache["blendx_ood"], cval["preds"]["blend_zo"], schema_snips, device, supports_ltk, dec_cache_s, eval_slots=False),
                }
                print(f"  [CountHead SNIPS {cname}] {ch_summary_s[cname]}", flush=True)
            results["part2_count_head_snips"] = ch_summary_s
            save_progress(results)

        base = peft_gs.unload()
        del peft_gs
        gc.collect(); torch.cuda.empty_cache()

    # Part 1c: BlendSNIPS Stop-Debiased PoE
    if "part1c_blendsnips_stop_debiased" not in results:
        print("\n=== Part 1c: BlendSNIPS Stop-Debiased PoE ===", flush=True)
        results["part1c_blendsnips_stop_debiased"], base = compute_blendsnips_stop_debiased_poe(base, tokenizer, device)
        print(json.dumps(results["part1c_blendsnips_stop_debiased"], indent=2), flush=True)
        save_progress(results)

    # Part 1c: NLU++ Complete Granular Audit (Multi OA, K=0/1/2/3/4+, trigger rate, McNemar)
    if "part1c_nlupp_granular" not in results:
        print("\n=== Part 1c: NLU++ 5-Fold Granular Audit ===", flush=True)
        results["part1c_nlupp_granular"], base = run_nlupp_granular_audit(base, tokenizer, device, supports_ltk)
        print(json.dumps({k: v for k, v in results["part1c_nlupp_granular"].items() if k != "by_k"}, indent=2), flush=True)
        save_progress(results)

    # Free base model before Part 3 training!
    del base
    gc.collect(); torch.cuda.empty_cache()

    # Part 3: Causal Training-Prior K-Distribution Intervention on MixATIS
    if "part3_causal_k_prior" not in results:
        print("\n=== Part 3: Causal Training-Prior K-Distribution Intervention (10% / 27% / 50% K=3) ===", flush=True)
        results["part3_causal_k_prior"] = run_causal_k_prior_intervention(train_atis, splits_atis, schema_atis, device)
        save_progress(results)

    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    save_progress(results)
    print(f"\n=== ALL SCRIPT A EXPERIMENTS COMPLETE in {results['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
