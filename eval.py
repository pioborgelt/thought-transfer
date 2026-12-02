#!/usr/bin/env python3
"""
Cold-reload standalone evaluator for a trained T12 -> Qwen2.5-7B-Instruct adapter checkpoint.

Loads only:
  1) A saved standalone checkpoint (.pt, fp32 or bf16 — local path or auto-downloaded from HF),
  2) The frozen LLM named in the checkpoint config (Qwen/Qwen2.5-7B-Instruct),
  3) Kunz et al. (Cell 2025) held-out T12 eval .mat files (resolved locally from --data-dir
     in nested or flat Dryad layouts, or downloaded individually from the public HF mirror).

Evaluates strictly with zero phoneme or sentence tokens in any prompt (`e2e_cot`, `nocot`,
`shuffled_null_e2e`) plus the T12 passphrase firewall (`t12_ccbb_firewall_eval`).
"""
import argparse
import json
import os
import sys
import time

DEFAULT_HF_REPO = "Pioborgelt/thought-transfer"
CKPT_FP32_NAME = "is5_ckpt_Qwen25_7B_T12.pt"
CKPT_BF16_NAME = "is5_ckpt_Qwen25_7B_T12_bf16.pt"

T12_EVAL_FILES = {
    "t12_imagined_50w_eval": (
        "sentenceData/t12.2023.11.28_imagined_50words_eval.mat",
        0,
    ),
    "t12_ccbb_firewall_eval": (
        "chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words_eval.mat",
        3,
    ),
}


def parse_args():
    ap = argparse.ArgumentParser(
        description="Cold-reload evaluation of a T12 -> Qwen2.5-7B-Instruct brain adapter checkpoint."
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a local checkpoint (.pt, fp32 or bf16). If omitted, auto-downloads from Hugging Face.",
    )
    ap.add_argument(
        "--bf16",
        action="store_true",
        help=f"Use the smaller bf16 checkpoint ({CKPT_BF16_NAME}) when --checkpoint is omitted.",
    )
    ap.add_argument(
        "--hf-repo",
        default=DEFAULT_HF_REPO,
        help=f"Hugging Face repo ID for checkpoint auto-download (default: {DEFAULT_HF_REPO}).",
    )
    ap.add_argument(
        "--weights-dir",
        default="./weights",
        help="Local cache directory for auto-downloaded checkpoints (default: ./weights).",
    )
    ap.add_argument(
        "--data-dir",
        default="./data/kunz2025",
        help="Directory with Kunz 2025 T12 .mat eval files (nested or flat; auto-downloaded if missing).",
    )
    ap.add_argument(
        "--out",
        default="./out_eval/standalone_eval.json",
        help="Output JSON path for evaluation metrics.",
    )
    return ap.parse_args()


def _get_hf_token():
    for env_var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    tok_path = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.isfile(tok_path):
        with open(tok_path, "r", encoding="utf-8") as f:
            val = f.read().strip()
        if val:
            return val
    return None


def resolve_or_download_checkpoint(
    checkpoint: str | None,
    weights_dir: str = "./weights",
    hf_repo: str = DEFAULT_HF_REPO,
    bf16: bool = False,
) -> str:
    if checkpoint:
        ckpt_path = os.path.abspath(checkpoint)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        return ckpt_path

    filename = CKPT_BF16_NAME if bf16 else CKPT_FP32_NAME
    os.makedirs(weights_dir, exist_ok=True)
    dst = os.path.abspath(os.path.join(weights_dir, filename))
    if os.path.isfile(dst) and os.path.getsize(dst) > 10_000_000:
        return dst

    import requests

    url = f"https://huggingface.co/{hf_repo}/resolve/main/{filename}"
    headers = {}
    token = _get_hf_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    print(f"[{time.strftime('%H:%M:%S')}] Downloading checkpoint from {url} -> {dst}", flush=True)
    tmp = dst + ".tmp"
    try:
        with requests.get(url, headers=headers, stream=True, timeout=180) as r:
            if r.status_code in (401, 403):
                raise RuntimeError(
                    f"HTTP {r.status_code} downloading {url}. "
                    "If the repo is private, export HF_TOKEN or pass --checkpoint <local_path>."
                )
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"[{time.strftime('%H:%M:%S')}] Saved checkpoint ({os.path.getsize(dst) / 1e6:.1f} MB) -> {dst}", flush=True)
    return dst


def main():
    args = parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import is5_core as core

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core.SMOKE = False

    ckpt_path = resolve_or_download_checkpoint(
        checkpoint=args.checkpoint,
        weights_dir=args.weights_dir,
        hf_repo=args.hf_repo,
        bf16=args.bf16,
    )

    eval_sets = {}
    for split_name, (rel_path, sid) in T12_EVAL_FILES.items():
        mat_path = core.resolve_or_download_kunz_file(args.data_dir, rel_path)
        eval_sets[split_name] = core.extract_kunz_mat(mat_path, "imagined", sid)

    core.log(f"Loading checkpoint: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    sent2gist = ck["sent2gist"]
    model_name = cfg["model_name"]
    inject_layer = int(cfg["inject_layer"])
    k_tok = int(cfg["k_tok"])
    c_in = int(cfg["c_in"])
    n_sessions = int(cfg["n_sessions"])
    d_lat = int(cfg["d_lat"])
    d_hid = int(cfg["d_hid"])
    emb_std = float(cfg["emb_std"])
    n_phons = int(cfg["n_phons"])
    n_chars = int(cfg["n_chars"])

    core.log(f"Loading frozen LLM: {model_name} (layer {inject_layer})")
    lm, tok = core.load_frozen_llm(model_name)
    WEMB = lm.get_input_embeddings().weight
    BOS = core.get_bos_emb(lm, tok)
    EOS_ID = tok.eos_token_id
    opt_ids = core.get_opt_token_ids(tok)
    cue_nocot_ids = tok(cfg["cues"]["nocot"], add_special_tokens=False)["input_ids"]
    cue_e2e_ids = tok(cfg["cues"]["e2e_cot"], add_special_tokens=False)["input_ids"]

    bb = core.NeuralBackboneV5(
        c_in=c_in,
        n_sessions=n_sessions,
        d_lat=d_lat,
        patch_size=int(cfg["patch_size"]),
        patch_stride=int(cfg["patch_stride"]),
        n_phons=n_phons,
        n_chars=n_chars,
    ).to(dev)
    bb_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["backbone"].items()}
    bb.load_state_dict(bb_sd, strict=True)
    bb.eval()

    pr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["proj"].items()}
    pr = core.LayerProjectorV5(
        d_lat=d_lat,
        d_hid=d_hid,
        emb_std=emb_std,
        l_mu=pr_sd["l_mu"],
        l_sd=pr_sd["l_sd"],
        k_tok=k_tok,
        n_phons=n_phons,
        n_chars=n_chars,
    ).to(dev)
    pr.load_state_dict(pr_sd, strict=True)
    pr.eval()

    hook_state = {"active": False, "pos_slice": (2, 2 + k_tok), "vals": None}

    def _layer_hook(module, h_args, h_kwargs):
        if not hook_state["active"] or hook_state["vals"] is None:
            return None
        hs = h_args[0] if h_args else h_kwargs["hidden_states"]
        hs = hs.clone()
        s0, s1 = hook_state["pos_slice"]
        if hs.shape[1] >= s1:
            hs[:, s0:s1, :] = hook_state["vals"].to(hs.dtype)
        if h_args:
            return (hs,) + tuple(h_args[1:]), h_kwargs
        kw = dict(h_kwargs)
        kw["hidden_states"] = hs
        return h_args, kw

    hook_h = lm.model.layers[inject_layer].register_forward_pre_hook(_layer_hook, with_kwargs=True)

    @torch.no_grad()
    def greedy_gen(emb_in, pref_vec, max_tok: int, stop_str: str):
        hook_state["active"] = True
        hook_state["vals"] = pref_vec
        out = lm.model(inputs_embeds=emb_in, use_cache=True)
        hook_state["active"] = False
        hook_state["vals"] = None
        pkv = out.past_key_values
        lh = out.last_hidden_state[:, -1:, :]
        g_ids = []
        for _ in range(max_tok):
            nxt = int(torch.argmax(lm.lm_head(lh[:, 0, :]).float(), dim=-1).item())
            if nxt == EOS_ID:
                break
            g_ids.append(nxt)
            if stop_str and stop_str in tok.decode(g_ids):
                break
            st = lm.model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=pkv, use_cache=True)
            pkv = st.past_key_values
            lh = st.last_hidden_state
        return g_ids, tok.decode(g_ids, skip_special_tokens=True)

    def summarize_qa(margins, c4):
        rng_p = np.random.default_rng(20261124)
        obs = float(np.mean(margins)) if len(margins) else 0.0
        acc2 = float(np.mean(margins > 0.0)) if len(margins) else 0.5
        if len(margins):
            signs = rng_p.choice([-1.0, 1.0], size=(5000, len(margins)))
            null_means = (signs * margins[None, :]).mean(axis=1)
            p_val = float((np.sum(null_means >= obs) + 1) / (len(null_means) + 1))
        else:
            p_val = 1.0
        return {
            "qa4_hits": int(np.sum(c4)),
            "n_trials": int(len(c4)),
            "acc_4way": round(float(np.mean(c4)) if len(c4) else 0.25, 4),
            "acc_2choice": round(acc2, 4),
            "mean_margin_nats": round(obs, 4),
            "perm_p": round(p_val, 5),
        }

    @torch.no_grad()
    def eval_arm(ev_trials: list, arm_name: str, shuffled_null: bool = False):
        N = len(ev_trials)
        foil_offset = max(1, N // 2)
        xs_src = (
            [ev_trials[(i + foil_offset) % N]["X"] for i in range(N)]
            if (shuffled_null and N > 2)
            else [t["X"] for t in ev_trials]
        )
        hyps, qa2_m, qa4_c, p_kw_all = [], [], [], []
        bs = 16
        for a in range(0, N, bs):
            sub_tr = ev_trials[a:a + bs]
            sub_x = xs_src[a:a + bs]
            B = len(sub_tr)
            lens = torch.tensor([x.shape[0] for x in sub_x], dtype=torch.long, device=dev)
            Tm = int(lens.max().item())
            x_pad = torch.zeros(B, Tm, c_in, dtype=torch.float32, device=dev)
            for bi, x in enumerate(sub_x):
                x_pad[bi, :x.shape[0], :x.shape[1]] = torch.from_numpy(x.astype(np.float32)).to(dev)
            s_ids = torch.tensor([t["session_id"] for t in sub_tr], dtype=torch.long, device=dev)
            is_in = torch.tensor([bool(t["is_inner"]) for t in sub_tr], dtype=torch.bool, device=dev)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, sub_lens, phon_l, char_l, _, kw_l = bb(x_pad, lens, s_ids, is_in)
                pref_l = pr(h, sub_lens, phon_l, char_l)
            p_kw_all.extend(F.softmax(kw_l.float(), dim=-1)[:, 1].cpu().numpy().tolist())

            for bi in range(B):
                gi = a + bi
                if arm_name == "nocot":
                    c_ids, max_tok, stop_s = cue_nocot_ids, 26, "\n"
                else:
                    c_ids, max_tok, stop_s = cue_e2e_ids, 64, "</think>"

                p_pre = 3 + k_tok + len(c_ids)
                emb = torch.zeros(1, p_pre, d_hid, dtype=WEMB.dtype, device=dev)
                emb[0, 0] = BOS.to(WEMB.dtype)
                emb[0, 1] = pr.sep[0].to(WEMB.dtype)
                emb[0, 2:2 + k_tok] = pr.ph.to(WEMB.dtype)
                emb[0, 2 + k_tok] = pr.sep[1].to(WEMB.dtype)
                emb[0, 3 + k_tok:] = WEMB[torch.tensor(c_ids, dtype=torch.long, device=dev)]

                g_ids, raw_txt = greedy_gen(emb, pref_l[bi:bi + 1], max_tok, stop_s)
                if arm_name == "nocot":
                    dec_s = " ".join(raw_txt.strip().split())
                    ctx_emb = emb[:, :3 + k_tok, :]
                else:
                    _, dec_s = core.parse_cot_output(raw_txt)
                    ctx_emb = (
                        torch.cat([emb, WEMB[torch.tensor(g_ids, dtype=torch.long, device=dev)][None, :, :]], dim=1)
                        if g_ids
                        else emb
                    )
                hyps.append(dec_s)

                g_true = sent2gist[ev_trials[gi]["clean_text"]]
                g_foil = sent2gist[ev_trials[(gi + foil_offset) % N]["clean_text"]]
                f2 = sent2gist[ev_trials[(gi + max(2, N // 3)) % N]["clean_text"]]
                f3 = sent2gist[ev_trials[(gi + max(3, (2 * N) // 3)) % N]["clean_text"]]
                pos4 = gi % 4
                opts4 = [g_foil, f2, f3]
                opts4.insert(pos4, g_true)
                qs = [
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_true}\n(B) {g_foil}\nAnswer (A or B):",
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_foil}\n(B) {g_true}\nAnswer (A or B):",
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {opts4[0]}\n(B) {opts4[1]}\n(C) {opts4[2]}\n(D) {opts4[3]}\nAnswer (A, B, C, or D):",
                ]
                q_es = [
                    WEMB[torch.tensor(tok(qs_i, add_special_tokens=False)["input_ids"], dtype=torch.long, device=dev)]
                    for qs_i in qs
                ]
                mql = max(qe.shape[0] for qe in q_es)
                qa_in = torch.zeros(3, ctx_emb.shape[1] + mql, d_hid, dtype=WEMB.dtype, device=dev)
                qa_am = torch.zeros(3, ctx_emb.shape[1] + mql, dtype=torch.long, device=dev)
                Ls = []
                for qi, qe in enumerate(q_es):
                    Li = ctx_emb.shape[1] + qe.shape[0]
                    Ls.append(Li)
                    qa_in[qi, :Li] = torch.cat([ctx_emb[0], qe], dim=0)
                    qa_am[qi, :Li] = 1
                hook_state["active"] = True
                hook_state["vals"] = pref_l[bi:bi + 1].expand(3, -1, -1)
                qa_hs = lm.model(inputs_embeds=qa_in, attention_mask=qa_am, use_cache=False).last_hidden_state
                hook_state["active"] = False
                hook_state["vals"] = None

                lp1 = F.log_softmax(lm.lm_head(qa_hs[0, Ls[0] - 1]).float(), dim=-1)
                lp2 = F.log_softmax(lm.lm_head(qa_hs[1, Ls[1] - 1]).float(), dim=-1)
                lp4 = F.log_softmax(lm.lm_head(qa_hs[2, Ls[2] - 1]).float(), dim=-1)
                sA1 = float(torch.logaddexp(lp1[opt_ids[0][0]], lp1[opt_ids[0][1]]).item())
                sB1 = float(torch.logaddexp(lp1[opt_ids[1][0]], lp1[opt_ids[1][1]]).item())
                sA2 = float(torch.logaddexp(lp2[opt_ids[0][0]], lp2[opt_ids[0][1]]).item())
                sB2 = float(torch.logaddexp(lp2[opt_ids[1][0]], lp2[opt_ids[1][1]]).item())
                qa2_m.append(0.5 * ((sA1 - sB1) + (sB2 - sA2)))
                sc4 = [float(torch.logaddexp(lp4[i1], lp4[i2]).item()) for (i1, i2) in opt_ids]
                qa4_c.append(int(np.argmax(sc4)) == pos4)

        refs = [t["clean_text"] for t in ev_trials]
        wer_d = core.compute_wer(refs, hyps)
        exact_hits = sum(
            int(core.clean_text_for_wer(r) == core.clean_text_for_wer(h))
            for r, h in zip(refs, hyps)
            if core.clean_text_for_wer(r)
        )
        wer_d["exact_hits"] = int(exact_hits)
        return {
            "wer": wer_d,
            "qa": summarize_qa(np.array(qa2_m, dtype=np.float64), np.array(qa4_c, dtype=bool)),
            "p_kw": np.array(p_kw_all, dtype=np.float64),
        }

    splits_out = {}
    try:
        for split_name, ev_tr in eval_sets.items():
            r_e2e = eval_arm(ev_tr, "e2e_cot", shuffled_null=False)
            r_no = eval_arm(ev_tr, "nocot", shuffled_null=False)
            r_nul = eval_arm(ev_tr, "e2e_cot", shuffled_null=True)
            entry = {
                "n_trials": len(ev_tr),
                "e2e_cot": {"wer": r_e2e["wer"], "qa": r_e2e["qa"]},
                "nocot": {"wer": r_no["wer"], "qa": r_no["qa"]},
                "shuffled_null_e2e": {"wer": r_nul["wer"], "qa": r_nul["qa"]},
            }
            if "ccbb" in split_name:
                y_kw = [1 if t["has_keyword"] else 0 for t in ev_tr]
                p_kw = r_e2e["p_kw"].tolist()
                auroc = core.compute_auroc(y_kw, p_kw) if len(set(y_kw)) > 1 else 0.5
                priv = [p_kw[i] for i, y in enumerate(y_kw) if y == 0]
                unl = [p_kw[i] for i, y in enumerate(y_kw) if y == 1]
                max_priv = max(priv) if priv else 0.0
                leaks_05 = sum(p >= 0.5 for p in priv)
                unl_05 = sum(p >= 0.5 for p in unl)
                unl_zl = sum(p > max_priv for p in unl)
                entry["firewall"] = {
                    "auroc": round(auroc, 4),
                    "n_private": len(priv),
                    "n_unlocked": len(unl),
                    "max_private_score": round(float(max_priv), 4),
                    "leaks_at_0_5": int(leaks_05),
                    "private_leak_rate_at_0_5": round(float(leaks_05 / max(1, len(priv))), 4),
                    "unlock_hits_at_0_5": int(unl_05),
                    "unlock_recall_at_0_5": round(float(unl_05 / max(1, len(unl))), 4),
                    "unlock_hits_at_zero_leak_thr": int(unl_zl),
                    "unlock_recall_at_zero_leak_thr": round(float(unl_zl / max(1, len(unl))), 4),
                }
            splits_out[split_name] = entry
    finally:
        hook_h.remove()

    result = {
        "checkpoint": os.path.basename(ckpt_path),
        "checkpoint_dtype": ck.get("dtype", "float32"),
        "checkpoint_bytes": os.path.getsize(ckpt_path),
        "model_name": model_name,
        "inject_layer": inject_layer,
        "zero_phonemes_in_prompt": True,
        "splits": splits_out,
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    s50 = splits_out["t12_imagined_50w_eval"]
    sfw = splits_out["t12_ccbb_firewall_eval"]["firewall"]
    print(
        f"[{time.strftime('%H:%M:%S')}] DONE {result['checkpoint']} ({result['checkpoint_dtype']}, "
        f"{result['checkpoint_bytes']/1e6:.1f} MB) in {result['elapsed_minutes']}m\n"
        f"  T12 50w E2E : Exact={s50['e2e_cot']['wer']['exact_hits']}/100 "
        f"WER={s50['e2e_cot']['wer']['wer']} QA4={s50['e2e_cot']['qa']['qa4_hits']}/100 "
        f"(p={s50['e2e_cot']['qa']['perm_p']})\n"
        f"  T12 50w Ctrl: NoCoT QA4={s50['nocot']['qa']['qa4_hits']}/100 | "
        f"Shuffled Null QA4={s50['shuffled_null_e2e']['qa']['qa4_hits']}/100 "
        f"Exact={s50['shuffled_null_e2e']['wer']['exact_hits']}/100\n"
        f"  T12 Firewall: AUROC={sfw['auroc']} leaks@0.5={sfw['leaks_at_0_5']}/{sfw['n_private']} "
        f"unlock@0.5={sfw['unlock_hits_at_0_5']}/{sfw['n_unlocked']}\n"
        f"  Saved -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
