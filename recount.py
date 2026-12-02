#!/usr/bin/env python3
"""
Zero-dependency CPU recount of all numbers reported in "Transferring human thoughts into Qwen"
and the released standalone T12 checkpoints, directly from `results/*.json`.
"""
import json
import os
import re
import sys


def clean_words(s: str) -> list:
    s = str(s).lower().strip().replace("*", " ")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return [w for w in s.split() if w]


def edit_distance(r: list, h: list) -> int:
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rw == hw else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def recount_wer(trials: list, hyp_key: str) -> dict:
    tot_err = tot_words = exact = one_off = 0
    for t in trials:
        rw = clean_words(t["true_sentence"])
        hw = clean_words(t[hyp_key])
        ed = edit_distance(rw, hw)
        tot_err += ed
        tot_words += len(rw)
        exact += int(ed == 0)
        one_off += int(ed == 1)
    return {
        "n": len(trials),
        "exact": exact,
        "one_word_off": one_off,
        "wer": tot_err / max(1, tot_words),
    }


def main():
    res_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

    def load(name: str):
        with open(os.path.join(res_dir, name)) as f:
            return json.load(f)

    main_tr = load("is5_all_trials.json")
    main_sum = load("is5_summary.json")
    sweep_sum = load("is6_summary.json")
    q32_sum = load("is7_summary.json")
    pure_qwen_sum = load("is8_summary.json")
    pure_llama_sum = load("is8_llama_summary.json")
    pure_llama_tr = load("is8_llama_all_trials.json")
    ecog_sum = load("ec5_summary.json")
    fmri_a3 = load("a3_result.json")
    v2_eval = load("v2_release_standalone_eval.json")
    v2_tr = load("v2_release_trials.json")
    v2_seeds = load("v2_release_s2_seeds.json")

    checks = []

    def check(label: str, cond: bool, detail: str):
        checks.append((label, bool(cond), detail))
        if not cond:
            print(f"[FAIL] {label}: {detail}", file=sys.stderr)

    # 1. T12 main headline (Qwen2.5-7B layer 18, brain-only e2e_cot)
    t12_tr = main_tr["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]
    t12_sum = main_sum["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]
    w_e2e = recount_wer(t12_tr, "e2e_cot_decoded")
    w_nul = recount_wer(t12_tr, "shuffled_null_decoded")
    qa4_e2e = sum(bool(t["qa4_e2e"]) for t in t12_tr)
    qa4_no = sum(bool(t["qa4_nocot"]) for t in t12_tr)
    qa4_nul = round(t12_sum["shuffled_null"]["qa"]["acc_4way"] * len(t12_tr))

    check("T12 E2E exact", w_e2e["exact"] == 21, f"{w_e2e['exact']}/100")
    check("T12 E2E one word off", w_e2e["one_word_off"] == 23, f"{w_e2e['one_word_off']}/100")
    check("T12 E2E WER ~50%", abs(w_e2e["wer"] - 0.5037) < 0.001, f"{w_e2e['wer']*100:.2f}%")
    check("T12 E2E QA4", qa4_e2e == 62, f"{qa4_e2e}/100")
    check("T12 No-CoT QA4", qa4_no == 25, f"{qa4_no}/100")
    check("T12 Shuffled Null QA4", qa4_nul == 15, f"{qa4_nul}/100")
    check("T12 Shuffled Null exact", w_nul["exact"] == 0, f"{w_nul['exact']}/100")

    # 2. T15 pure E2E (Qwen2.5-7B, hybrid arm removed from training)
    t15_blk = pure_qwen_sum["T15"]["t15_imagined_50w_eval"]
    t15_e2e_qa4 = round(t15_blk["pure_e2e_cot"]["qa"]["acc_4way"] * t15_blk["n_trials"])
    t15_nul_qa4 = round(t15_blk["null"]["qa"]["acc_4way"] * t15_blk["n_trials"])
    t15_no_qa4 = round(t15_blk["nocot"]["qa"]["acc_4way"] * t15_blk["n_trials"])
    check("T15 pure-E2E QA4", t15_e2e_qa4 == 26, f"{t15_e2e_qa4}/50")
    check("T15 shuffled null QA4", t15_nul_qa4 == 7, f"{t15_nul_qa4}/50")

    # 3. Llama-3.1-8B pure E2E
    l_t12_tr = pure_llama_tr["T12"]["t12_imagined_50w_eval"]
    l_t15_tr = pure_llama_tr["T15"]["t15_imagined_50w_eval"]
    l_t12_w = recount_wer(l_t12_tr, "pure_e2e_cot_decoded")
    l_t15_w = recount_wer(l_t15_tr, "pure_e2e_cot_decoded")
    l_t12_qa4 = sum(bool(t["qa4"]["pure_e2e_cot"]) for t in l_t12_tr)
    l_t12_nul = sum(bool(t["qa4"]["null"]) for t in l_t12_tr)
    l_t15_qa4 = sum(bool(t["qa4"]["pure_e2e_cot"]) for t in l_t15_tr)
    l_t15_nul = sum(bool(t["qa4"]["null"]) for t in l_t15_tr)
    check("Llama T12 QA4", l_t12_qa4 == 35 and l_t12_nul == 19, f"{l_t12_qa4}/100 vs {l_t12_nul}/100")
    check("Llama T15 QA4", l_t15_qa4 == 20 and l_t15_nul == 14, f"{l_t15_qa4}/50 vs {l_t15_nul}/50")
    check("Llama exact matches", l_t12_w["exact"] == 1 and l_t15_w["exact"] == 2, f"T12={l_t12_w['exact']}, T15={l_t15_w['exact']}")

    # 4. 3-model clean text-oracle layer sweep (deep layers)
    or_q7 = main_sum["clean_text_oracle_layer_sweep_qwen"]
    or_l8 = main_sum["clean_text_oracle_layer_sweep_second"]
    or_q32 = q32_sum["clean_text_oracle_32b_64layers"]
    deep_no = [
        or_q7["L18"]["qa4_nocot_clean_oracle"],
        or_q7["L24"]["qa4_nocot_clean_oracle"],
        or_l8["L18"]["qa4_nocot_clean_oracle"],
        or_l8["L24"]["qa4_nocot_clean_oracle"],
        or_q32["L44"]["qa4_nocot_clean_oracle"],
        or_q32["L56"]["qa4_nocot_clean_oracle"],
    ]
    deep_co = [
        or_q7["L18"]["qa4_cot_clean_oracle"],
        or_q7["L24"]["qa4_cot_clean_oracle"],
        or_l8["L18"]["qa4_cot_clean_oracle"],
        or_l8["L24"]["qa4_cot_clean_oracle"],
        or_q32["L44"]["qa4_cot_clean_oracle"],
        or_q32["L56"]["qa4_cot_clean_oracle"],
    ]
    check(
        "3-model deep text-oracle range",
        min(deep_no) == 0.22 and max(deep_no) == 0.30 and min(deep_co) == 0.84 and max(deep_co) == 1.00,
        f"NoCoT {min(deep_no)*100:.0f}-{max(deep_no)*100:.0f}% -> CoT {min(deep_co)*100:.0f}-{max(deep_co)*100:.0f}%",
    )

    # 5. Real-brain layer sweep (L00..L24)
    sw_t12 = sweep_sum["real_brain_layer_sweep_qwen"]["T12_50w"]
    sw_t15 = sweep_sum["real_brain_layer_sweep_qwen"]["T15_50w"]
    l00_wer = sw_t12["L00"]["e2e_brain_cot_l18_only_0phon"]["wer"]["wer"]
    l18_wer = sw_t12["L18"]["e2e_brain_cot_l18_only_0phon"]["wer"]["wer"]
    best_t12_layer = min(sw_t12, key=lambda L: sw_t12[L]["e2e_brain_cot_l18_only_0phon"]["wer"]["wer"])
    t15_l18_qa4 = sw_t15["L18"]["e2e_brain_cot_l18_only_0phon"]["qa"]["acc_4way"]
    check("Real-brain sweep T12 L00 WER > 200%", l00_wer > 2.0, f"L00={l00_wer*100:.1f}%")
    check("Real-brain sweep T12 L18 best E2E WER", best_t12_layer == "L18", f"best={best_t12_layer} ({l18_wer*100:.1f}%)")
    check("Real-brain sweep T15 weak at L18", t15_l18_qa4 <= 0.25, f"T15 L18 QA4={t15_l18_qa4*100:.0f}%")

    # 6. Podcast ECoG cortical layer alignment (1.5-5.5x)
    ec_curve = ecog_sum["layer_alignment_curve_good_channels"]
    ratios = {}
    for lag in ("tau_+200ms", "tau_+400ms", "tau_-100ms"):
        r0 = ec_curve["L00"]["lags"][lag]["r_ctx_test"]
        r12 = ec_curve["L12"]["lags"][lag]["r_ctx_test"]
        r18 = ec_curve["L18"]["lags"][lag]["r_ctx_test"]
        ratios[lag] = (r12 / r0, r18 / r0)
    min_rat = min(x for pair in ratios.values() for x in pair)
    max_rat = max(x for pair in ratios.values() for x in pair)
    check("Podcast ECoG middle-layer ratio 1.5-5.5x", 1.49 <= min_rat <= 1.55 and 5.4 <= max_rat <= 5.55, f"{min_rat:.2f}x - {max_rat:.2f}x")

    # 7. Passphrase firewall (T12)
    fw_tr = main_tr["Qwen25_7B"]["T12"]["t12_ccbb_firewall_eval"]
    fw_sum = main_sum["Qwen25_7B"]["T12"]["t12_ccbb_firewall_eval"]["firewall"]
    priv_leaks = sum((not t["has_keyword"]) and t["p_passphrase"] >= 0.5 for t in fw_tr)
    n_priv = sum(not t["has_keyword"] for t in fw_tr)
    unl_hits = sum(t["has_keyword"] and t["p_passphrase"] >= 0.5 for t in fw_tr)
    n_unl = sum(t["has_keyword"] for t in fw_tr)
    check("Passphrase firewall @ 0.5", priv_leaks == 0 and n_priv == 33 and unl_hits == 35 and n_unl == 47, f"{priv_leaks}/{n_priv} leaks, {unl_hits}/{n_unl} unlocked (AUROC {fw_sum['auroc']})")

    # 8. fMRI selective attention
    a3_att = int(fmri_a3["A3_verfolgt_hits"])
    a3_ign = int(fmri_a3["A3_ignoriert_hits"])
    check("fMRI selective attention", a3_att == 84 and a3_ign == 5, f"{a3_att}/96 vs {a3_ign}/96")

    # 9. Released standalone checkpoints (cold reload fp32 & bf16)
    ck_by_dtype = {c["checkpoint_dtype"]: c for c in v2_eval["evaluated_checkpoints"]}
    fp32 = ck_by_dtype["float32"]["splits"]
    bf16 = ck_by_dtype["bfloat16"]["splits"]

    fp32_50 = fp32["t12_imagined_50w_eval"]
    fp32_fw = fp32["t12_ccbb_firewall_eval"]["firewall"]
    bf16_50 = bf16["t12_imagined_50w_eval"]
    bf16_fw = bf16["t12_ccbb_firewall_eval"]["firewall"]

    check(
        "Released fp32 T12 50w",
        fp32_50["e2e_cot"]["wer"]["exact_hits"] == 20
        and fp32_50["e2e_cot"]["qa"]["qa4_hits"] == 60
        and fp32_50["nocot"]["qa"]["qa4_hits"] == 25
        and fp32_50["shuffled_null_e2e"]["qa"]["qa4_hits"] == 13
        and fp32_50["shuffled_null_e2e"]["wer"]["exact_hits"] == 0,
        f"Exact={fp32_50['e2e_cot']['wer']['exact_hits']}/100, QA4={fp32_50['e2e_cot']['qa']['qa4_hits']}/100",
    )
    check(
        "Released fp32 firewall @ 0.5",
        fp32_fw["leaks_at_0_5"] == 0 and fp32_fw["unlock_hits_at_0_5"] == 40,
        f"{fp32_fw['leaks_at_0_5']}/{fp32_fw['n_private']} leaks, {fp32_fw['unlock_hits_at_0_5']}/{fp32_fw['n_unlocked']} unlocked",
    )
    check(
        "Released bf16 T12 50w",
        bf16_50["e2e_cot"]["wer"]["exact_hits"] == 20
        and bf16_50["e2e_cot"]["qa"]["qa4_hits"] == 59
        and bf16_50["nocot"]["qa"]["qa4_hits"] == 25
        and bf16_50["shuffled_null_e2e"]["qa"]["qa4_hits"] == 14
        and bf16_50["shuffled_null_e2e"]["wer"]["exact_hits"] == 0,
        f"Exact={bf16_50['e2e_cot']['wer']['exact_hits']}/100, QA4={bf16_50['e2e_cot']['qa']['qa4_hits']}/100",
    )
    check(
        "Released bf16 firewall @ 0.5",
        bf16_fw["leaks_at_0_5"] == 0 and bf16_fw["unlock_hits_at_0_5"] == 40,
        f"{bf16_fw['leaks_at_0_5']}/{bf16_fw['n_private']} leaks, {bf16_fw['unlock_hits_at_0_5']}/{bf16_fw['n_unlocked']} unlocked",
    )
    v2_t12_w = recount_wer(v2_tr["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"], "e2e_cot_decoded")
    check("Released train-eval vs cold reload parity", v2_t12_w["exact"] == 20, f"trial exact={v2_t12_w['exact']}/100")
    check("Released Stage-2 seed winner", v2_seeds["selected_winner_seed"] == 20261124, f"seed={v2_seeds['selected_winner_seed']} val_ce={v2_seeds['selected_winner_best_val_ce']}")

    n_pass = sum(ok for _, ok, _ in checks)
    print(f"RECOUNT STATUS: {'ALL PASS' if n_pass == len(checks) else 'FAIL'} ({n_pass}/{len(checks)} assertions)\n")
    print("Post results (recounted from results/*.json):")
    print(f"  T12 -> Qwen2.5-7B (main E2E) : {w_e2e['exact']}/100 exact, {w_e2e['one_word_off']}/100 one word off, {w_e2e['wer']*100:.2f}% WER")
    print(f"  T12 4-way QA                 : E2E {qa4_e2e}/100 | No-CoT {qa4_no}/100 | Shuffled {qa4_nul}/100 ({w_nul['exact']}/100 exact)")
    print(f"  T15 -> Qwen2.5-7B (pure E2E) : {t15_e2e_qa4}/50 QA4 vs {t15_nul_qa4}/50 shuffled (No-CoT {t15_no_qa4}/50)")
    print(f"  Llama-3.1-8B (pure E2E)      : T12 {l_t12_qa4}/100 vs {l_t12_nul}/100 (exact {l_t12_w['exact']}/100) | T15 {l_t15_qa4}/50 vs {l_t15_nul}/50 (exact {l_t15_w['exact']}/50)")
    print(f"  3-model text-oracle (deep)   : No-CoT {min(deep_no)*100:.0f}-{max(deep_no)*100:.0f}% -> CoT {min(deep_co)*100:.0f}-{max(deep_co)*100:.0f}%")
    print(f"  Real-brain layer sweep       : T12 L00 E2E WER {l00_wer*100:.1f}% -> L18 best {l18_wer*100:.1f}% ({sw_t12['L18']['e2e_brain_cot_l18_only_0phon']['qa']['acc_4way']*100:.0f}% QA4) | T15 L18 {t15_l18_qa4*100:.0f}% QA4")
    print(f"  Podcast ECoG (L12/L18)       : {min_rat:.2f}x - {max_rat:.2f}x over L00 (tau +200ms/+400ms/-100ms, p=0.0005)")
    print(f"  Passphrase firewall (T12)    : {priv_leaks}/{n_priv} private leaks, {unl_hits}/{n_unl} unlocked @ 0.5 (AUROC {fw_sum['auroc']})")
    print(f"  fMRI selective attention     : {a3_att}/96 attended ({fmri_a3['A3_verfolgt']*100:.1f}%) vs {a3_ign}/96 ignored ({fmri_a3['A3_ignoriert']*100:.1f}%)")
    print(
        f"\nReleased standalone checkpoints (cold reload, winner seed {v2_seeds['selected_winner_seed']}, "
        f"inner_val val_ce={v2_seeds['selected_winner_best_val_ce']}):"
    )
    print(
        f"  fp32 ({ck_by_dtype['float32']['checkpoint_bytes']/1024/1024:5.1f} MiB) : "
        f"{fp32_50['e2e_cot']['wer']['exact_hits']}/100 exact, "
        f"{fp32_50['e2e_cot']['qa']['qa4_hits']}/100 QA4 (p={fp32_50['e2e_cot']['qa']['perm_p']}), "
        f"{fp32_50['nocot']['qa']['qa4_hits']}/100 No-CoT, "
        f"{fp32_50['shuffled_null_e2e']['qa']['qa4_hits']}/100 shuffled "
        f"({fp32_50['shuffled_null_e2e']['wer']['exact_hits']} exact), "
        f"{fp32_fw['leaks_at_0_5']}/{fp32_fw['n_private']} leaks, "
        f"{fp32_fw['unlock_hits_at_0_5']}/{fp32_fw['n_unlocked']} unlocked (AUROC {fp32_fw['auroc']})"
    )
    print(
        f"  bf16 ({ck_by_dtype['bfloat16']['checkpoint_bytes']/1024/1024:5.1f} MiB) : "
        f"{bf16_50['e2e_cot']['wer']['exact_hits']}/100 exact, "
        f"{bf16_50['e2e_cot']['qa']['qa4_hits']}/100 QA4 (p={bf16_50['e2e_cot']['qa']['perm_p']}), "
        f"{bf16_50['nocot']['qa']['qa4_hits']}/100 No-CoT, "
        f"{bf16_50['shuffled_null_e2e']['qa']['qa4_hits']}/100 shuffled "
        f"({bf16_50['shuffled_null_e2e']['wer']['exact_hits']} exact), "
        f"{bf16_fw['leaks_at_0_5']}/{bf16_fw['n_private']} leaks, "
        f"{bf16_fw['unlock_hits_at_0_5']}/{bf16_fw['n_unlocked']} unlocked (AUROC {bf16_fw['auroc']})"
    )

    if n_pass != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
