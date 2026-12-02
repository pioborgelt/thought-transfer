#!/usr/bin/env python3
"""
Train the T12 -> Qwen2.5-7B-Instruct (layer 18) brain adapter from scratch.

Locates the 7 Kunz et al. (Cell 2025) T12 .mat files under `--data-dir` (nested Dryad layout
or flat directory) and downloads only missing files from the public HuggingFace mirror. Trains
Stage 1B (80 epochs) and Stage 2 (22 epochs) via `is5_core.py`, saves standalone `fp32` and
`bf16` checkpoints, and writes held-out evaluation JSONs.

Pass `--s2-seeds 20261124,20261125,20261126` to run a multi-seed Stage-2 sweep selecting the
winner strictly by lowest internal validation loss (`inner_val` `val_ce`) without touching
the held-out eval splits during selection.
"""
import argparse
import gc
import json
import os
import re
import shutil
import sys
import time

T12_TRAIN_FILES = [
    ("sentenceData/t12.2023.11.28_attempted_50words.mat", "attempted", 0),
    ("sentenceData/t12.2023.11.28_imagined_50words.mat", "imagined", 0),
    ("chittychittybangbang/t12.2024.12.06_chittychittybangbang_50words.mat", "imagined", 1),
    ("chittychittybangbang/t12.2024.12.17_chittychittybangbang_50words.mat", "imagined", 2),
    ("chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words.mat", "imagined", 3),
]
T12_EVAL_FILES = {
    "t12_imagined_50w_eval": ("sentenceData/t12.2023.11.28_imagined_50words_eval.mat", 0),
    "t12_ccbb_firewall_eval": ("chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words_eval.mat", 3),
}
T12_KUNZ_FILES = [rel for rel, _, _ in T12_TRAIN_FILES] + [rel for rel, _ in T12_EVAL_FILES.values()]
SESSION_MAP = {
    "t12.2023.11.28": 0,
    "t12.2024.12.06": 1,
    "t12.2024.12.17": 2,
    "t12.2024.12.19": 3,
}
EVAL_SESSION_IDS = {
    "t12_imagined_50w_eval": 0,
    "t12_ccbb_firewall_eval": 3,
}
FP32_KEEP_KEYS = {"l_mu", "l_sd", "gain", "gauss_k"}
S2_LOG_RE = re.compile(
    r"\[Qwen25_7B\|T12 S2\] ep=(\d+)/(\d+) fit_ce=([0-9.]+) val_ce=([0-9.]+) best=([0-9.]+) \(([0-9.]+)m\)"
)


def parse_args():
    ap = argparse.ArgumentParser(
        description="Train T12 -> Qwen2.5-7B-Instruct (layer 18) adapter and save standalone checkpoints."
    )
    ap.add_argument(
        "--data-dir",
        default="./data/kunz2025",
        help="Directory with Kunz 2025 T12 .mat files (nested or flat; auto-downloaded if missing).",
    )
    ap.add_argument(
        "--out-dir",
        default="./out_t12",
        help="Output directory for standalone checkpoints and evaluation JSONs.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261124,
        help="Random seed for Stage 1B and default Stage 2.",
    )
    ap.add_argument(
        "--s2-seeds",
        default=None,
        help="Optional comma-separated Stage-2 seeds for strict inner_val selection (default: single --seed).",
    )
    ap.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Frozen HuggingFace causal LM identifier.",
    )
    ap.add_argument(
        "--layer",
        type=int,
        default=18,
        help="Residual-stream layer index for brain-vector injection.",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    import numpy as np
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import is5_core as core

    try:
        import nltk
        nltk.download("cmudict", quiet=True)
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
    except Exception:
        pass

    t0 = time.time()
    out_dir = os.path.abspath(args.out_dir)
    data_dir = os.path.abspath(args.data_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    core.SMOKE = os.environ.get("SMOKE_TEST", os.environ.get("IS5_SMOKE", "0")) == "1"
    core.OUT_DIR = out_dir
    core.SEED = int(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    s2_seeds = (
        [int(x) for x in args.s2_seeds.split(",") if x.strip()]
        if args.s2_seeds
        else [int(args.seed)]
    )

    t12_tr = []
    for rel_path, mode_tag, sid in T12_TRAIN_FILES:
        mat_path = rel_path if core.SMOKE else core.resolve_or_download_kunz_file(data_dir, rel_path)
        t12_tr.extend(core.extract_kunz_mat(mat_path, mode_tag, sid))

    t12_evals = {}
    for split_name, (rel_path, sid) in T12_EVAL_FILES.items():
        mat_path = rel_path if core.SMOKE else core.resolve_or_download_kunz_file(data_dir, rel_path)
        t12_evals[split_name] = core.extract_kunz_mat(mat_path, "imagined", sid)

    c_in = max(
        t["X"].shape[1]
        for t in t12_tr + t12_evals["t12_imagined_50w_eval"] + t12_evals["t12_ccbb_firewall_eval"]
    )
    core.log(
        f"Loaded T12-only (train={len(t12_tr)}, eval_50w={len(t12_evals['t12_imagined_50w_eval'])}, "
        f"eval_ccbb={len(t12_evals['t12_ccbb_firewall_eval'])}, c_in={c_in})"
    )

    bb_t12, t12_fit, t12_val, t12_anc = core.train_neural_backbone(
        "T12",
        [],
        [],
        t12_tr,
        [t for ev in t12_evals.values() for t in ev],
        {},
        p1_pre_epochs=0,
        p1_adapt_epochs=80,
    )

    core.log(f"Loading frozen LLM: {args.model} (layer {args.layer})")
    lm, tok = core.load_frozen_llm(args.model)
    WEMB = lm.get_input_embeddings().weight
    d_hid = int(WEMB.shape[1])
    emb_std = float(WEMB.float().std().item())
    sent2gist = core.pregenerate_semantic_qa_intents(t12_evals, lm, tok)

    def to_cpu_sd(sd: dict, cast_bf16: bool = False) -> dict:
        out = {}
        for k, v in sd.items():
            t = v.detach().cpu()
            if cast_bf16 and t.is_floating_point() and k not in FP32_KEEP_KEYS:
                t = t.to(torch.bfloat16)
            else:
                t = t.float() if t.is_floating_point() else t
            out[k] = t
        return out

    orig_log = core.log
    seed_records = []
    rep_t12, tr_t12 = None, None
    single_seed_mode = (len(s2_seeds) == 1)

    seed_tmp = os.path.join(out_dir, "_seed_tmp")
    if not single_seed_mode:
        os.makedirs(seed_tmp, exist_ok=True)

    for s_idx, s2_seed in enumerate(s2_seeds):
        orig_log(f"Stage-2 seed {s_idx + 1}/{len(s2_seeds)}: seed={s2_seed}")
        core.SEED = s2_seed
        torch.manual_seed(s2_seed)
        np.random.seed(s2_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s2_seed)

        curve = []

        def _capture_log(msg: str):
            orig_log(msg)
            m = S2_LOG_RE.search(msg)
            if m:
                curve.append({
                    "ep": int(m.group(1)),
                    "total_ep": int(m.group(2)),
                    "fit_ce": float(m.group(3)),
                    "val_ce": float(m.group(4)),
                    "best_val_ce": float(m.group(5)),
                    "elapsed_min": float(m.group(6)),
                })

        core.log = _capture_log
        t_s = time.time()
        try:
            rep_cur, tr_cur = core.train_and_eval_on_frozen_llm(
                "Qwen25_7B",
                "T12",
                bb_t12,
                [],
                t12_fit,
                t12_val,
                t12_evals if single_seed_mode else {},
                t12_anc,
                sent2gist,
                lm,
                tok,
                args.layer,
                p2_epochs=22,
                run_unscripted_chat=False,
            )
        finally:
            core.log = orig_log

        raw_src = os.path.join(out_dir, "is5_ckpt_Qwen25_7B_T12.pt")
        if single_seed_mode:
            raw_path = raw_src
            rep_t12, tr_t12 = rep_cur, tr_cur
        else:
            raw_path = os.path.join(seed_tmp, f"raw_seed_{s2_seed}.pt")
            shutil.move(raw_src, raw_path)

        seed_records.append({
            "seed_index": s_idx,
            "s2_seed": s2_seed,
            "best_val_ce": curve[-1]["best_val_ce"] if curve else 999.0,
            "final_fit_ce": curve[-1]["fit_ce"] if curve else 999.0,
            "elapsed_min": round((time.time() - t_s) / 60.0, 2),
            "curve": curve,
            "raw_ckpt_path": raw_path,
        })
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    winner = min(seed_records, key=lambda r: r["best_val_ce"])
    raw_ckpt = torch.load(winner["raw_ckpt_path"], map_location="cpu", weights_only=True)
    bb_sd = raw_ckpt["backbone"]
    pr_sd = raw_ckpt["proj"]

    for req_k in ("gauss_k", "inner_gain", "inner_bias", "day_w.0", "day_w.3", "keyword_head.weight"):
        assert req_k in bb_sd, f"Missing backbone key: {req_k}"
    for req_k in ("l_mu", "l_sd", "gain", "ph", "sep", "queries"):
        assert req_k in pr_sd, f"Missing projector key: {req_k}"

    n_bb_params = sum(int(v.numel()) for k, v in bb_sd.items() if k != "gauss_k")
    n_pr_params = sum(int(v.numel()) for k, v in pr_sd.items() if k not in ("l_mu", "l_sd"))
    config = {
        "model_name": args.model,
        "inject_layer": int(args.layer),
        "k_tok": 40,
        "c_in": int(c_in),
        "n_sessions": 4,
        "d_lat": 1024,
        "patch_size": 14,
        "patch_stride": 3,
        "d_hid": d_hid,
        "emb_std": emb_std,
        "n_phons": len(core.ARPABET_PHONEMES),
        "n_chars": len(core.CHAR_VOCAB),
        "arpabet_phonemes": list(core.ARPABET_PHONEMES),
        "char_vocab": core.CHAR_VOCAB,
        "session_map": SESSION_MAP,
        "eval_session_ids": EVAL_SESSION_IDS,
        "kunz_dataset_doi": "10.5061/dryad.gf1vhhn1j",
        "kunz_t12_files": T12_KUNZ_FILES,
        "cues": {
            "nocot": "\nDecoded thought:",
            "e2e_cot": "\n<think>\nNeural phonemes:",
        },
        "s1b_seed": int(args.seed),
        "seed": int(winner["s2_seed"]),
        "s2_seed_sweep_candidates": s2_seeds,
        "selected_winner_best_val_ce": winner["best_val_ce"],
        "p1_adapt_epochs": 80,
        "p2_epochs": 22,
        "firewall_fixed_threshold": 0.5,
        "n_backbone_params": n_bb_params,
        "n_projector_params": n_pr_params,
        "n_total_adapter_params": n_bb_params + n_pr_params,
    }

    fp32_path = os.path.join(out_dir, "is5_ckpt_Qwen25_7B_T12.pt")
    bf16_path = os.path.join(out_dir, "is5_ckpt_Qwen25_7B_T12_bf16.pt")

    torch.save({
        "format_version": "is5_t12_standalone_v2",
        "dtype": "float32",
        "config": config,
        "sent2gist": sent2gist,
        "backbone": to_cpu_sd(bb_sd, cast_bf16=False),
        "proj": to_cpu_sd(pr_sd, cast_bf16=False),
    }, fp32_path)
    torch.save({
        "format_version": "is5_t12_standalone_v2",
        "dtype": "bfloat16",
        "fp32_kept_keys": sorted(FP32_KEEP_KEYS),
        "config": config,
        "sent2gist": sent2gist,
        "backbone": to_cpu_sd(bb_sd, cast_bf16=True),
        "proj": to_cpu_sd(pr_sd, cast_bf16=True),
    }, bf16_path)

    if os.path.isdir(seed_tmp):
        shutil.rmtree(seed_tmp, ignore_errors=True)
    bb_only_path = os.path.join(out_dir, "is5_backbone_T12.pt")
    if os.path.exists(bb_only_path):
        os.remove(bb_only_path)

    if len(s2_seeds) > 1:
        sweep_report = {
            "selection_criterion": "min(inner_val_val_ce) with zero held-out eval access during selection",
            "s1b_seed": int(args.seed),
            "s2_seeds_evaluated": [{k: v for k, v in r.items() if k != "raw_ckpt_path"} for r in seed_records],
            "selected_winner_seed": winner["s2_seed"],
            "selected_winner_best_val_ce": winner["best_val_ce"],
        }
        with open(os.path.join(out_dir, "s2_seed_sweep_inner_val.json"), "w") as f:
            json.dump(sweep_report, f, indent=2)

    summary = {
        "experiment": "t12_adapter_training",
        "config": config,
        "checkpoint_fp32_bytes": os.path.getsize(fp32_path),
        "checkpoint_bf16_bytes": os.path.getsize(bf16_path),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
    }
    if rep_t12 is not None:
        summary["Qwen25_7B"] = {"T12": rep_t12}
    with open(os.path.join(out_dir, "t12_train_eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if tr_t12 is not None:
        with open(os.path.join(out_dir, "t12_train_eval_trials.json"), "w") as f:
            json.dump({"Qwen25_7B": {"T12": tr_t12}}, f, indent=2)

    core.log(
        f"Training complete in {summary['elapsed_minutes']}m | "
        f"winner_seed={winner['s2_seed']} (val_ce={winner['best_val_ce']:.4f}) | "
        f"fp32={fp32_path} ({summary['checkpoint_fp32_bytes']/1e6:.2f} MB) | "
        f"bf16={bf16_path} ({summary['checkpoint_bf16_bytes']/1e6:.2f} MB)"
    )
    if rep_t12 is None:
        core.log("Run `python eval.py --checkpoint <path>` to evaluate the selected standalone checkpoint.")


if __name__ == "__main__":
    main()
