# NetraOCR — baseline and fine-tuning

Netra-OCR ([Netra-Lab/Netra-OCR](https://huggingface.co/Netra-Lab/Netra-OCR), MIT) is a 19.2M-parameter
Khmer + English text-line recognizer trained on ~1.3M **synthetic printed** lines. In this study it plays two roles:

1. **Study-wide baseline** — the published model, run zero-shot, is the reference every other model is compared with.
2. **NetraOCR-FT** — the same model fully fine-tuned on handwriting, compared with its own baseline.

## Architecture (from the source)

| Stage | What happens |
|---|---|
| Pre-processing | grayscale → resize to 48 px high (aspect kept) → [0,1] → cut into 100 px chunks, 16 px overlap → normalize (x−0.5)/0.5 |
| CNN encoder | 7 conv layers (64→512 ch) with Squeeze-and-Excitation blocks, per chunk |
| Transformer encoder | patch projection + 2-layer Transformer (d=384) per chunk |
| Merger | chunk sequences concatenated + global position embeddings, BiLSTM smooths the chunk seams |
| Decoder | 2-layer Transformer decoder, autoregressive, cross-attends to the image sequence |
| Tokens | 2,101 tokens: Khmer **character clusters** (consonant + subscript + vowel), Latin per character |
| Post-processing | greedy decoding (KV cache), removal of runaway repeats / control chars |

## Experiments

| Setting | Init | Training data | Epochs / patience |
|---|---|---|---|
| `netra_zeroshot` | published | none | – |
| `netra_ft_gold` | published | class gold train (1,606 lines) | 20 / 5 |
| `netra_ft_all` | published | gold + 3 public handwritten sets (12,613 lines) | 10 / 3 |

Shared settings: full fine-tuning (all 19.2M params), AdamW, lr 1e-4 with 1 warm-up epoch then cosine to 1e-6,
batch 32, Netra's built-in augmentation (blur, noise, pixelation, thinning, shift). The best epoch is chosen on
**class val CER**; test is scored once with that checkpoint. We raised lr from Netra's default 3e-5 to 1e-4
because printed → handwritten is a large domain shift.

Data cleaning: empty labels and degenerate images (< 8 px, aspect > 60) are dropped from train (1 row).
Characters outside Netra's vocabulary (e.g. `ឪ`, `…`, `•`) are learned as `<unk>`; only 2 such characters occur in test.

## How to run

```bash
# once: inference env (project root)
python3 -m venv --system-site-packages .venv && .venv/bin/pip install "netra-ocr[cpu]" khmercut rapidfuzz
# once: training env (Netra's own training code)
git clone https://github.com/netra-ai-lab/Netra-OCR third_party/Netra-OCR
(cd third_party/Netra-OCR && VENV=$PWD/../../.venv-netra-train bash training/setup.sh)

# unpack Khmer_Handwritten_OCR_Dataset.zip and khmer_hw_ocr_v1.0_gold.zip into data/raw/, then:
bash models/netra/run_all.sh          # DEVICE=cuda on Colab/Kaggle, mps on Apple silicon
```

`run_all.sh` does: data prep → zero-shot predictions → two fine-tunes → ONNX export → test predictions →
`results/netra_results.md`. Single steps:

```bash
.venv/bin/python -m models.netra.predict --split test --out results/predictions/netra_zeroshot_test.csv
.venv/bin/python -m models.netra.predict --split test --bundle weights/netra_ft_all/recognition --out results/predictions/netra_ft_all_test.csv
.venv/bin/python -m evaluation.evaluate --pred results/predictions/netra_ft_all_test.csv --split test --name netra_ft_all
```

## Outputs

- `results/predictions/<model>_<split>.csv` — `id, pred` (submission format)
- `results/metrics/<model>_<split>.json` — CER / WER / exact match, overall, by script, by legibility
- `results/netra_results.md` — summary table
- `runs/<model>/` — `best.pth`, `metrics.csv`, `train.log` (not committed); `weights/<model>/recognition/` — ONNX bundle
