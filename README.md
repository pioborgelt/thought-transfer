# thought-transfer

Code, results and weights for [Transferring human thoughts into Qwen](https://ruxytrace.com/research/thought-transfer/).

A small adapter (about 49M parameters) maps brain recordings of silent speech into layer 18 of Qwen2.5-7B-Instruct. Qwen stays frozen, no LoRA. On 100 test recordings it writes 21 sentences back word for word.

## How it works

The adapter is in is5_core.py and has two parts.

The encoder (NeuralBackboneV5) is a 5-layer bidirectional GRU. It is first trained alone to predict phonemes from the recordings with a CTC loss (80 epochs).

The projector (LayerProjectorV5) uses cross-attention to turn the encoder output, including its phoneme predictions, into 40 vectors. Encoder and projector are then trained together through the frozen Qwen with the normal next-token loss on the text Qwen should write (22 epochs).

The prompt has 40 placeholder slots followed by:

```text
\n<think>\nNeural phonemes:
```

A forward pre-hook on model.layers[18] overwrites the slots with the 40 vectors. Qwen then writes the phonemes and the sentence into the thinking block. The prompt never contains words or phonemes from the sentence.

The passphrase lock is a small classifier head on the encoder. Below a score of 0.5 nothing is decoded.

## Numbers

Person T12, 100 test recordings, 50-word vocabulary. Guessing gives 25 on the meaning question.

| | Blog post | Released weights |
|---|---|---|
| Word for word | 21 | 20 |
| Right meaning, with thinking block | 62 | 60 |
| Right meaning, asked right away | 25 | 25 |
| Right meaning, swapped recording | 15 | 13 |
| Lock: private recordings let through | 0 of 33 | 0 of 33 |
| Lock: unlocked with passphrase | 35 of 47 | 40 of 47 |

The columns are two training runs of the same code. What Qwen wrote for every single recording is in results/.

It does not work on the study's 125,000-word recordings, and person T15 is much weaker than T12.

## Run it

Python 3.10+, a GPU with about 24 GB.

```bash
pip install -r requirements.txt
python recount.py                                  # recount all numbers, CPU, under a second
python eval.py --data-dir ./data/kunz2025          # test the released weights
python train_t12.py --data-dir ./data/kunz2025 --out-dir ./out_t12   # train from scratch, ~35 min on an A100
python depth_oracle.py --model Qwen/Qwen2.5-7B-Instruct              # depth test without brain data
```

eval.py downloads the weights from [Hugging Face](https://huggingface.co/Pioborgelt/thought-transfer) and the recordings it needs. Use --bf16 for the smaller weights file.

## Data and license

MIT. The recordings are not in this repository. They are public (CC0): Kunz et al., Cell 2025 ([Dryad](https://doi.org/10.5061/dryad.gf1vhhn1j)), Card et al., NEJM 2024 ([Dryad](https://doi.org/10.5061/dryad.dncjsxm85)), Tang et al., Nature Neuroscience 2023 (OpenNeuro ds003020, ds004510).

[Pio Borgelt](mailto:pio@ruxytrace.com) / [RuxyTrace](https://ruxytrace.com/)
