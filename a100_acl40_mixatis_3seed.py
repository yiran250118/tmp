#!/usr/bin/env python3
"""ACL 4.0 Default BIO-CRF CompPoE 3-Seed Replication on MixATIS + BlendATIS (Seeds 42, 43, 44).

Reuses saved Seed 42 (`mixatis_0x_vd_crf_s42` + `mixatis_0x_slots_first_vg`),
trains Seeds 43 and 44 with IDENTICAL unaugmented hyperparameters:
  - View D: Minimal BIO-CRF + Exact Joint NLL (2 epochs, lr=1e-4, head_lr_mult=10, gbs=48)
  - View G: Slots-First JSON (2 epochs, lr=2e-4, gbs=32, lazy prefix-constrained fallback)
Evaluates View D, View G, LinearMoE, CompPoE (w/o Verify), Forced-|I_D|, and CompPoE (Full)
across Dev, Test, Unseen 2-Clause, and BlendATIS (All, Zero-Ovlp, In-Vocab, K=2, K=3),
reporting per-seed metrics, exact McNemar wins/losses, consensus precision, and 3-Seed Mean+-SD!
"""
from __future__ import annotations

import gc
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from peft import PeftModel
import torch
from transformers import LogitsProcessorList

REPO_ROOT = Path("/content/slu-acl")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comppoe.constrained_decode import ExactKSourceLatticeState, ExactSourceLatticeProcessor, _ensure_prefix_tables
from comppoe.data import (
    compute_slu_metrics,
    factorized_slots_first_target,
    format_slots_first_prompt,
    load_benchmark_splits,
    parse_factorized,
)
from comppoe.poe_fusion import _logaddexp, mcnemar_exact, score_view_d_intents, score_view_d_slots, teacher_force_view_g
from comppoe.view_d import build_and_load_view_d_heads, load_base_causal_lm, load_tokenizer, predict_view_d, train_view_d
from comppoe.view_g import generate_view_g, train_view_g

OUT_DIR = Path("/content/drive/MyDrive/thesis_work/a100_acl40_final")
OUT_PATH = OUT_DIR / "mixatis_default_3seed_verify.json"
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


@torch.inference_mode()
def decode_exact_k_one(model, tokenizer, tokens, g_slots, exact_k, schema, device, supports_ltk):
    if exact_k == 0:
        return []
    prompt_str = format_slots_first_prompt(tokenizer, tokens)
    slots_prefix = factorized_slots_first_target({"tokens": list(tokens), "slots": list(g_slots), "intents": []})[:-2]
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = p_ids + tokenizer.encode(slots_prefix, add_special_tokens=False)
    in_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    proc = ExactKProcessor(tokenizer, tokens, schema, prompt_len=len(p_ids), exact_k=exact_k)
    kw = dict(
        input_ids=in_ids,
        attention_mask=torch.ones_like(in_ids),
        max_new_tokens=64,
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


def evaluate_seed(
    seed: int,
    vd_dir: Path,
    vg_dir: Path,
    eval_splits: Dict[str, Any],
    schema: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    tokenizer = load_tokenizer(MODEL_PATH)
    base = load_base_causal_lm(MODEL_PATH, gradient_checkpointing=False, dtype=torch.bfloat16)
    heads_d = build_and_load_view_d_heads(base, tokenizer, schema, device=device, heads_path=vd_dir / "context_heads.pt", head_type="crf")
    peft_m = PeftModel.from_pretrained(base, str(vd_dir / "lora_d"), adapter_name="view_d", is_trainable=False)
    peft_m.load_adapter(str(vg_dir / "lora_g"), adapter_name="view_g", is_trainable=False)
    peft_m = peft_m.to(device).eval(); heads_d.eval()
    supports_ltk = "logits_to_keep" in inspect.signature(peft_m.get_base_model().forward).parameters

    intent_to_idx = {k: i for i, k in enumerate(sorted(schema["intents"]))}
    type_to_idx = {t: i for i, t in enumerate(sorted(schema["slot_types"]))}
    allowed_i = set(schema["intents"])

    vg_cache_s42 = None
    if seed == 42:
        cp = Path("/content/drive/MyDrive/thesis_work/a100_final_backups/acl_ablations_a100/stage3a_slots_first_vg_preds.json")
        if cp.exists():
            vg_cache_s42 = json.loads(cp.read_text(encoding="utf-8"))["preds"]

    seed_res: Dict[str, Any] = {"seed": seed, "splits": {}}
    for sname in ("dev", "test", "unseen_2clause", "blendx_ood"):
        rows, intent_only = eval_splits[sname]
        vd_preds, _ = predict_view_d(peft_m, heads_d, tokenizer, rows, schema, device=device, adapter_name="view_d", batch_size=32)
        if vg_cache_s42 is not None and sname in vg_cache_s42:
            vg_preds = vg_cache_s42[sname]
            rep_stats = {"num_repaired": 0}
        else:
            vg_preds, rep_stats = generate_view_g(peft_m, tokenizer, rows, schema, device=device, batch_size=48, intent_only=intent_only, use_constrained_fallback=True, adapter_name="view_g")

        # Collect slot & intent disputes for batched View G teacher-forcing
        tf_queries: List[Tuple[Sequence[str], Any, Any]] = []
        slot_q_idx: Dict[Tuple[str, str], int] = {}
        int_q_idx: Dict[Tuple[str, str, str], int] = {}

        for r in rows:
            uid = r["id"]
            di = sorted(set(vd_preds[uid]["intents"])); gi = sorted(set(vg_preds[uid]["intents"]))
            ds = vd_preds[uid]["slots"]; gs = vg_preds[uid]["slots"]
            if (not intent_only) and sorted(ds) != sorted(gs):
                for tag, sl in (("D", ds), ("G", gs)):
                    slot_q_idx[(uid, tag)] = len(tf_queries)
                    tf_queries.append((r["tokens"], sl, gi))
            if di != gi:
                for stag, sl in (("D", ds), ("G", gs)):
                    for itag, iv in (("D", di), ("G", gi)):
                        int_q_idx[(uid, stag, itag)] = len(tf_queries)
                        tf_queries.append((r["tokens"], sl, iv))

        tf_out = teacher_force_view_g(peft_m, tokenizer, tf_queries, device=device, batch_size=32, adapter_name="view_g") if tf_queries else []

        methods = ["ViewD", "ViewG", "LinearMoE", "CompPoE_woVerify", "Forced_ID", "CompPoE_Full"]
        preds_m: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in methods}

        peft_m.set_adapter("view_g")
        sub_trig, cons_hits, cons_ok = 0, 0, 0

        for r in rows:
            uid = r["id"]
            di = sorted(set(vd_preds[uid]["intents"])); gi = sorted(set(vg_preds[uid]["intents"]))
            ds = [list(x) for x in vd_preds[uid]["slots"]]; gs = [list(x) for x in vg_preds[uid]["slots"]]

            # Slot fusion
            if intent_only or sorted(ds) == sorted(gs):
                s_poe = ds; s_moe = ds
            else:
                em = np.asarray(vd_preds[uid]["slot_emissions"], dtype=np.float64)
                d_sd = score_view_d_slots(em, ds, len(r["tokens"]), type_to_idx, crf=heads_d.crf)
                d_sg = score_view_d_slots(em, gs, len(r["tokens"]), type_to_idx, crf=heads_d.crf)
                g_sd = float(tf_out[slot_q_idx[(uid, "D")]][0])
                g_sg = float(tf_out[slot_q_idx[(uid, "G")]][0])
                s_poe = ds if (d_sd + g_sd >= d_sg + g_sg) else gs
                s_moe = ds if (_logaddexp(d_sd, g_sd) >= _logaddexp(d_sg, g_sg)) else gs

            # Intent fusion
            if di == gi:
                i_poe = di; i_moe = di
            else:
                il = np.asarray(vd_preds[uid]["intent_logits"], dtype=np.float64)
                d_id = score_view_d_intents(il, di, intent_to_idx)
                d_ig = score_view_d_intents(il, gi, intent_to_idx)
                g_id = 0.5 * (float(tf_out[int_q_idx[(uid, "D", "D")]][1]) + float(tf_out[int_q_idx[(uid, "G", "D")]][1]))
                g_ig = 0.5 * (float(tf_out[int_q_idx[(uid, "D", "G")]][1]) + float(tf_out[int_q_idx[(uid, "G", "G")]][1]))
                i_poe = di if (d_id + g_id >= d_ig + g_ig) else gi
                i_moe = di if (_logaddexp(d_id, g_id) >= _logaddexp(d_ig, g_ig)) else gi

            # Forced-|I_D| & Verify
            if len(di) != len(gi):
                dec = decode_exact_k_one(peft_m, tokenizer, r["tokens"], gs, len(di), schema, device, supports_ltk)
                gk = dec if dec is not None else gi
            else:
                gk = gi

            if set(gi).issubset(set(di)) and len(gi) < len(di):
                sub_trig += 1
                if set(gk) == set(di):
                    cons_hits += 1
                    if set(di) == set(r["intents"]):
                        cons_ok += 1
                    i_ver = di
                else:
                    i_ver = i_poe
            else:
                i_ver = i_poe

            preds_m["ViewD"][uid] = {"intents": di, "slots": ds}
            preds_m["ViewG"][uid] = {"intents": gi, "slots": gs}
            preds_m["LinearMoE"][uid] = {"intents": i_moe, "slots": s_moe}
            preds_m["CompPoE_woVerify"][uid] = {"intents": i_poe, "slots": s_poe}
            preds_m["Forced_ID"][uid] = {"intents": gk, "slots": s_poe}
            preds_m["CompPoE_Full"][uid] = {"intents": i_ver, "slots": s_poe}

        def eval_subset(sub_rows: Sequence[Dict[str, Any]], use_ia_only: bool) -> Dict[str, Any]:
            m_out = {}
            for m in methods:
                if use_ia_only:
                    ia = round(100.0 * sum(int(set(preds_m[m][r["id"]]["intents"]) == set(r["intents"])) for r in sub_rows) / max(1, len(sub_rows)), 2)
                    m_out[m] = {"IA": ia}
                else:
                    m_out[m] = {k: round(v, 2) for k, v in compute_slu_metrics(sub_rows, preds_m[m]).items()}
            def corr_vec(m: str) -> List[int]:
                if use_ia_only:
                    return [int(set(preds_m[m][r["id"]]["intents"]) == set(r["intents"])) for r in sub_rows]
                return [
                    int(
                        set(preds_m[m][r["id"]]["intents"]) == set(r["intents"])
                        and sorted(preds_m[m][r["id"]]["slots"]) == sorted([[int(a), int(b), str(k)] for a, b, k in r["slots"]])
                    )
                    for r in sub_rows
                ]
            vf = corr_vec("CompPoE_Full")
            mc = {
                "Full_vs_woVerify": mcnemar_exact(vf, corr_vec("CompPoE_woVerify")),
                "Full_vs_ViewD": mcnemar_exact(vf, corr_vec("ViewD")),
                "Full_vs_ViewG": mcnemar_exact(vf, corr_vec("ViewG")),
                "Full_vs_ForcedID": mcnemar_exact(vf, corr_vec("Forced_ID")),
            }
            return {"n": len(sub_rows), "metrics": m_out, "mcnemar": mc}

        if sname != "blendx_ood":
            s_entry = eval_subset(rows, use_ia_only=False)
            s_entry["subset_triggers"] = sub_trig
            s_entry["trigger_rate_pct"] = round(100.0 * sub_trig / max(1, len(rows)), 2)
            s_entry["consensus_hits"] = cons_hits
            s_entry["consensus_precision_pct"] = round(100.0 * cons_ok / max(1, cons_hits), 2)
            s_entry["vg_repaired"] = rep_stats.get("num_repaired", 0)
            seed_res["splits"][sname] = s_entry
        else:
            zo = [r for r in rows if not r.get("overlap_any", False)]
            iv_zo = [r for r in zo if set(r["intents"]).issubset(allowed_i)]
            k2 = [r for r in iv_zo if len(set(r["intents"])) == 2]
            k3 = [r for r in iv_zo if len(set(r["intents"])) == 3]
            seed_res["splits"]["blendx_all"] = eval_subset(rows, use_ia_only=True)
            seed_res["splits"]["blendx_all"]["subset_triggers"] = sub_trig
            seed_res["splits"]["blendx_all"]["trigger_rate_pct"] = round(100.0 * sub_trig / max(1, len(rows)), 2)
            seed_res["splits"]["blendx_all"]["consensus_hits"] = cons_hits
            seed_res["splits"]["blendx_all"]["consensus_precision_pct"] = round(100.0 * cons_ok / max(1, cons_hits), 2)
            seed_res["splits"]["blendx_zo"] = eval_subset(zo, use_ia_only=True)
            seed_res["splits"]["blendx_iv_zo"] = eval_subset(iv_zo, use_ia_only=True)
            seed_res["splits"]["blendx_k2"] = eval_subset(k2, use_ia_only=True)
            seed_res["splits"]["blendx_k3"] = eval_subset(k3, use_ia_only=True)

        print(f"  [Seed {seed} | {sname}] done.", flush=True)

    del peft_m, heads_d, base
    gc.collect(); torch.cuda.empty_cache()
    return seed_res


def main() -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    train_rows, eval_splits, schema = load_benchmark_splits(REPO_ROOT / "datasets", "mixatis")
    all_res: Dict[str, Any] = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {"seeds": {}}

    seed_dirs = {
        42: (
            OUT_DIR / "mixatis_0x_vd_crf_s42",
            Path("/content/drive/MyDrive/thesis_work/a100_final_backups/acl_ablations_a100/mixatis_0x_slots_first_vg"),
        ),
        43: (
            OUT_DIR / "mixatis_0x_vd_crf_s43",
            OUT_DIR / "mixatis_0x_vg_s43",
        ),
        44: (
            OUT_DIR / "mixatis_0x_vd_crf_s44",
            OUT_DIR / "mixatis_0x_vg_s44",
        ),
    }

    for seed in (42, 43, 44):
        skey = f"s{seed}"
        if skey in all_res["seeds"]:
            print(f"Skipping already evaluated {skey}", flush=True)
            continue
        vd_dir, vg_dir = seed_dirs[seed]

        if not (vd_dir / "context_heads.pt").exists():
            print(f"\n=== Training MixATIS Default View D (BIO-CRF + Exact NLL, seed={seed}) ===", flush=True)
            train_view_d(
                model_name_or_path=MODEL_PATH,
                train_rows=train_rows,
                dev_rows=eval_splits["dev"][0],
                schema=schema,
                output_dir=vd_dir,
                device=device,
                seed=seed,
                epochs=2,
                lr=1e-4,
                head_lr_multiplier=10.0,
                global_batch_size=48,
                micro_batch_size=8,
                max_tokens_per_microbatch=2400,
                head_type="crf",
                loss_mode="exact_nll",
                schema_intent_bridge=True,
                gradient_checkpointing=False,
                log_every=100,
            )
            gc.collect(); torch.cuda.empty_cache()

        if not (vg_dir / "lora_g" / "adapter_config.json").exists():
            print(f"\n=== Training MixATIS Default View G (Slots-First JSON, seed={seed}) ===", flush=True)
            train_view_g(
                model_name_or_path=MODEL_PATH,
                train_rows=train_rows,
                dev_rows=eval_splits["dev"][0],
                schema=schema,
                output_dir=vg_dir,
                device=device,
                seed=seed,
                epochs=2,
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

        print(f"\n=== Evaluating MixATIS Default Seed {seed} across all splits ===", flush=True)
        all_res["seeds"][skey] = evaluate_seed(seed, vd_dir, vg_dir, eval_splits, schema, device)
        OUT_PATH.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")

    # Compute 3-Seed Mean +- SD summary across all splits & methods!
    summary: Dict[str, Any] = {}
    sample_splits = list(all_res["seeds"]["s42"]["splits"].keys())
    for sp in sample_splits:
        summary[sp] = {}
        methods = list(all_res["seeds"]["s42"]["splits"][sp]["metrics"].keys())
        for m in methods:
            summary[sp][m] = {}
            metric_keys = list(all_res["seeds"]["s42"]["splits"][sp]["metrics"][m].keys())
            for mk in metric_keys:
                vals = [float(all_res["seeds"][f"s{sd}"]["splits"][sp]["metrics"][m][mk]) for sd in (42, 43, 44)]
                summary[sp][m][mk] = {
                    "mean": round(float(np.mean(vals)), 2),
                    "sd": round(float(np.std(vals, ddof=1)), 2),
                    "per_seed": vals,
                }
        # Also sum K=3 / BlendX Full_vs_woVerify wins/losses across all 3 seeds!
        tot_w = sum(all_res["seeds"][f"s{sd}"]["splits"][sp]["mcnemar"]["Full_vs_woVerify"]["win"] for sd in (42, 43, 44))
        tot_l = sum(all_res["seeds"][f"s{sd}"]["splits"][sp]["mcnemar"]["Full_vs_woVerify"]["loss"] for sd in (42, 43, 44))
        summary[sp]["pooled_3seed_Full_vs_woVerify"] = {"win": tot_w, "loss": tot_l}

    all_res["summary_3seed"] = summary
    all_res["total_elapsed_sec"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    print("\n=== 3-SEED DEFAULT MIXATIS SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
