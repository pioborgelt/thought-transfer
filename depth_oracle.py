#!/usr/bin/env python3
"""
Brain-free Clean-Text-Oracle layer sweep (`is5_core.run_clean_text_oracle_layer_sweep`).

Injects zero-noise ground-truth text residual states at layers {0, 6, 12, 18, 24} (capped at
n_layers - 2) into a frozen causal LM and compares direct 4-way QA (`nocot`) against writing
out a `<think>` block first (`cot`). Requires no brain-recording downloads.
"""
import argparse
import json
import os
import sys
import time

# The 50 held-out 50-word Kunz et al. (Cell 2025, CC0) T15 evaluation sentences.
FALLBACK_50_SENTENCES = [
    "They are coming outside.",
    "Are you tired?",
    "It is right here.",
    "I am not okay.",
    "My nurse is right outside.",
    "I am not going.",
    "Are you going outside?",
    "It is okay.",
    "Where is it?",
    "Hello how are you?",
    "My glasses are clean.",
    "My glasses are comfortable.",
    "I feel very hungry.",
    "You are not right.",
    "Do you feel comfortable?",
    "Please bring my glasses here.",
    "I am going outside.",
    "I need my glasses.",
    "Please tell my family.",
    "I am okay.",
    "How do you like my music?",
    "I hope it is clean.",
    "What do you do?",
    "Bring my glasses please.",
    "How do you feel?",
    "Do not feel bad?",
    "That is very clean.",
    "They are coming here.",
    "Please clean it.",
    "I am thirsty.",
    "My computer is clean.",
    "They have faith.",
    "Faith is good.",
    "My nurse is outside.",
    "I do not feel comfortable.",
    "Here is my computer.",
    "They are going outside.",
    "I am not hungry.",
    "No.",
    "I like my nurse.",
    "My family is here.",
    "I feel very comfortable.",
    "It is comfortable.",
    "My family is outside.",
    "My family is very comfortable.",
    "I am outside.",
    "Bring my glasses here.",
    "It is good.",
    "Yes.",
    "I need you.",
]


def parse_args():
    ap = argparse.ArgumentParser(
        description="Run the brain-free Clean-Text-Oracle depth/CoT layer sweep on a frozen LLM."
    )
    ap.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace causal LM identifier.",
    )
    ap.add_argument(
        "--out",
        default="./out_oracle.json",
        help="Output JSON path for the layer sweep results.",
    )
    return ap.parse_args()


def load_eval_sentences() -> list:
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    trials_path = os.path.join(repo_dir, "results", "is5_all_trials.json")
    if os.path.isfile(trials_path):
        with open(trials_path) as f:
            d = json.load(f)
        tr = d.get("Qwen25_7B", {}).get("T15", {}).get("t15_imagined_50w_eval", [])
        if len(tr) == 50:
            return [t["true_sentence"] for t in tr]
    return list(FALLBACK_50_SENTENCES)


def main():
    args = parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import is5_core as is5

    t0 = time.time()
    is5.SMOKE = False
    sentences = load_eval_sentences()
    eval_trials = [{"clean_text": s} for s in sentences]

    print(f"[{time.strftime('%H:%M:%S')}] Loading frozen LLM: {args.model}", flush=True)
    lm, tok = is5.load_frozen_llm(args.model)
    sent2gist = is5.pregenerate_semantic_qa_intents({"oracle_50w": eval_trials}, lm, tok)
    sweep = is5.run_clean_text_oracle_layer_sweep(eval_trials, sent2gist, lm, tok)

    result = {
        "model": args.model,
        "n_sentences": len(eval_trials),
        "n_layers": len(lm.model.layers),
        "clean_text_oracle_layer_sweep": sweep,
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nClean-Text-Oracle Layer Sweep ({args.model}, N={len(eval_trials)}):")
    for layer_key, row in sweep.items():
        print(
            f"  {layer_key}: NoCoT QA4={row['qa4_nocot_clean_oracle']*100:5.1f}% "
            f"(QA2={row['qa2_nocot_clean_oracle']*100:5.1f}%) -> "
            f"CoT QA4={row['qa4_cot_clean_oracle']*100:5.1f}% "
            f"(QA2={row['qa2_cot_clean_oracle']*100:5.1f}%)"
        )
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
