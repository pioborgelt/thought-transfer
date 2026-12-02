# thought-transfer

Code, per-recording results and trained weights for [Transferring human thoughts into Qwen](https://ruxytrace.com/research/thought-transfer/).

This injects intracranial inner-speech recordings into layer 18 of a frozen Qwen2.5-7B-Instruct through a small trained adapter (~49M parameters). At eval time the prompt has no sentence or phoneme tokens. The model writes the decoded thought into a `<think>` block and then answers a 4-way meaning question.

## How it works

Qwen2.5-7B-Instruct stays completely frozen (`requires_grad=False`, no LoRA). Only the encoder (`NeuralBackboneV5`) and cross-attention projector (`LayerProjectorV5`) in `is5_core.py` are trained on Kunz et al.'s public T12 recordings (50-word vocabulary; open-vocabulary 125k splits do not work).

Layers 0 through 17 never see brain data and only see learned placeholder slots. A PyTorch forward pre-hook on `model.layers[18]` overwrites those 40 slots with the projected brain vectors during prefill, right before the literal prompt `\n<think>\nNeural phonemes:`. During generation the hook stays off so the injected state lives in the KV cache from layer 18 upward.

`results/is5_all_trials.json` keeps all comparison arms from the post. Every headline number uses the brain-only `e2e_cot` arm, never the hybrid phoneme-lattice arm.

## Released weights

Trained `T12 -> Qwen2.5-7B` adapter checkpoints are hosted on Hugging Face at [Pioborgelt/thought-transfer](https://huggingface.co/Pioborgelt/thought-transfer) in `fp32` (~188 MB) and `bf16` (~94 MB). Cold-loaded against Kunz's held-out T12 recordings, `fp32` gets 20/100 exact, 60/100 4-way QA, 0/33 private leaks and 40/47 unlocked (`bf16`: 59/100 QA).

## Reproduce

Needs Python 3.10+ and a ~24 GB GPU (`torch>=2.15`, `transformers==4.48.3`; older `torch 2.4.1` under-converged Stage 2).

```bash
pip install -r requirements.txt
python recount.py
```

`recount.py` verifies all numbers from the post and the released weights on CPU in under a second.

```bash
python eval.py --data-dir ./data/kunz2025
```

`eval.py` downloads the `fp32` checkpoint from Hugging Face automatically (use `--bf16` for the smaller file or `--checkpoint <path>` for a local one). If you already have Kunz's `.mat` files from Dryad (`10.5061/dryad.gf1vhhn1j`), drop them anywhere inside `--data-dir` to run offline; otherwise `eval.py` and `train_t12.py` fetch just the needed T12 files from the public HuggingFace mirror (`raei/Kunz-2025-InnerSpeechMotorCortexImplicationsSpeechNeuroprostheses`).

```bash
python depth_oracle.py --model Qwen/Qwen2.5-7B-Instruct
python train_t12.py --data-dir ./data/kunz2025 --out-dir ./out_t12
```

`depth_oracle.py` runs the brain-free depth/CoT sweep without downloading recordings. `train_t12.py` trains the T12 adapter from scratch (~35 min on an A100).

## Data and license

MIT licensed. Brain recordings are not redistributed here and come from public CC0 deposits: Kunz et al. (Cell 2025, `10.5061/dryad.gf1vhhn1j`), Card et al. (NEJM 2024, `10.5061/dryad.dncjsxm85`), Zada et al. (OpenNeuro `ds005574`) and Tang et al. (OpenNeuro `ds003020`, `ds004510`).

[Pio Borgelt](mailto:pio@ruxytrace.com) / [RuxyTrace](https://ruxytrace.com/)
