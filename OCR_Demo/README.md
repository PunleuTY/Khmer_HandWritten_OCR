# Khmer Handwritten OCR

Model files now resolve through `model_sources.json` using the same pinned Hugging Face sources as the repository copy of the demo. Downloads occur during initial loading, before recognition timing. The default cache is `~/.cache/khmer-ocr-demo`, outside this folder. Set `HF_HUB_OFFLINE=1` to reuse fully cached snapshots, or `OCR_MODEL_SOURCE=local` to explicitly use the retained local assets. Persistent model reuse and Single Model Testing share the resolved models.

Local Streamlit demo for the Year 4 Computer Vision final project. Upload one cropped handwritten line, optionally enter its transcription and click **Recognize All Models**. Results appear in registry order as each recognizer finishes. The comparison table shows KHCWER scores and recognition times for that image. Inputs stay local.

## Model availability

| Option | Status | Files and behavior |
|---|---|---|
| Netra-OCR (Zero-shot Baseline) | Tested | Official Netra-OCR 1.1.0 line recognition, autoregressive decoding with beam width 3. The checkpoint automatically downloads and caches. |
| Fine-tuned CRNN | Tested | The supplied models/CRNN + CTC package. Its weights match the Experiment 2 checkpoint byte for byte. Uses the package's expanded vocabulary and author decoder. |
| Fine-tuned Tesseract | Tested inference | Uses models/tesseract/khm_handwriting.traineddata and summary.json. Runs Tesseract 5, LSTM OEM 1 and the confirmed PSM 13. |
| PP-OCRv5 Stage 10 | Tested on CPU | Uses the supplied training checkpoint and a reconstructed advanced decoder. |
| PaddleOCR-VL (LoRA Fine-tuned) | Tested on CUDA | Loads the supplied PaddleOCR-VL-0.9B base and Khmer handwriting adapter into an isolated PyTorch process. |
| Netra-OCR (Fine-tuned) | ONNX Runtime CPU | Gold + Public checkpoint `netra_ft_all-recognition` with greedy autoregressive decoding. |

The fine-tuned CRNN uses grayscale, bilinear resizing at height 64, proportional width rounded and limited to 16–1800, and pixels divided by 255. The width limits can compress or stretch a line. There is no batch padding for one image. The CPU and CUDA paths use the same preprocessing and decoder. Its pretrained model is attributed to [mengheang](https://huggingface.co/mengheang/khmer-handwritten-ocr) and released under CC BY-NC 4.0.

Netra uses `netra_ocr.recognition.recognize(..., beam_width=3, decoder="ar")` with the official preprocessing and vocabulary. The default checkpoint is `khmerocr_cluster_ar.pth` from [Darayut/khmer-text-recognition](https://huggingface.co/Darayut/khmer-text-recognition). The tested Hugging Face snapshot is `3c29a40302ee5d6baaf97b50c75ca0421683cd8b`. The API follows the repository default when downloading. Netra 1.4.0 uses a different decoder API without beam width, so the isolated environment is pinned to 1.1.0. Historical Netra evaluation artifacts were unavailable. The previous saved `original` results belong to the pretrained CRNN.

Tesseract has been verified with its custom language directory, its LSTM engine and PSM 13. The original Tesseract notebook was unavailable. The adapter sends a lossless PNG at the original resolution and strips CLI framing characters only. The summary's khmernormalizer setting could not be verified as inference postprocessing. Exact prediction parity with the author's Tesseract evaluation is unverified.

## PP-OCRv5 Stage 10

The app decodes the original upload bytes with OpenCV in BGR. It resizes to height 48 with stretch 1.5 and caps the width at 1536, normalizes pixels to −1 through 1, and pads with zeros on the right. The full CTC sequence goes to the decoder. The worker verifies the six selection hashes, source commit, patch, checkpoint keys and shapes, and 184-class dictionary order. It retains the NRTR head and loads the supplied training checkpoint.

The Paddle worker loads and warms up on first use. Its CPU PyTorch GRUs and language-model data stay in the app process for reuse. This isolates the verified Windows DLL conflict. Recognition time adds Paddle preprocessing and forward time to parent decoding and reranking time. JSON transfer between the two is outside both intervals. The logger `inference.pp_ocrv5` at INFO reports CTC and GRU shapes and the winning contributions.

From this folder, with general_env activated, set up the Stage 10 runtime once:

```powershell
git clone --depth 1 --branch v3.3.0 https://github.com/PaddlePaddle/PaddleOCR.git .paddleocr-source
python -m venv --system-site-packages .venv-paddle
.\.venv-paddle\Scripts\python.exe -m pip install -r requirements-paddle.txt
```

The worker checks source commit `c2b0390d9a89ee76148be5c9d758a028527214d4` and applies the supplied patch once. For a different location set `PPOCR_SOURCE` or `PPOCR_PYTHON` before starting Streamlit. CPU is the tested default. Set `PPOCR_DEVICE=gpu:0` only with a compatible PaddlePaddle GPU build in that worker environment. The GRUs stay on CPU. The word prior uses PyICU when installed and the same ICU `km_KH` word iterator from Windows `icu.dll` otherwise. ICU dictionary versions can segment differently.

### Reconstructed scoring

Beam pruning keeps 96 prefixes at each step using the top 16 classes plus the required CTC blank and repeat transitions. It ranks by visual CTC log mass plus alpha times cumulative forward LM log probability plus beta times character count. The visual mass stores separate blank and nonblank paths. The character models use recursive suffix interpolation with the supplied smoothing strength and an add-one unigram base with an unknown bucket.

Final reranking uses visual log mass divided by CTC steps, alpha times forward log probability per character, beta times characters per CTC step, gamma times mean add-one unigram log probability per ICU token, reverse-weighted reverse LM log probability per character, and the two unmodified mean Khmer GRU scores with their configured weights. Empty sequences use a denominator of at least one. The length term uses the shared number of time steps, so it varies across candidates. Forward LM is included once in the final sum. OOV, character lexicon and separate word bigram terms stay disabled. Output uses NFC and removes U+200B after selecting a candidate.

The original Stage 10 scoring formula is unavailable. These documented conventions are a reconstruction. Historical validation CER and ICU WER use a different method. Saved original Stage 10 validation predictions were unavailable for parity checking. The optional missing neural_history.json and README.txt are training documentation and are not needed at runtime.

## PaddleOCR-VL setup

From the demo folder with `general_env` activated, create the dedicated worker environment if it does not already exist:

```powershell
python -m venv --system-site-packages .venv-paddleocr-vl
.\.venv-paddleocr-vl\Scripts\python.exe -m pip install -r requirements-paddleocr-vl.txt
```

The worker inherits the existing PyTorch and torchvision wheels and pins the inference dependencies separately. It uses Transformers and PEFT directly on Windows. Keep the base and LoRA files in `models/paddleocr_vl/base_model` and `models/paddleocr_vl/adapter`. The worker loads both offline. It loads the local base architecture first with eager attention, attaches the local LoRA weights, verifies the active adapter and compares the loaded LoRA tensors to the checkpoint. It loads the processor from the base folder and the output tokenizer from the adapter folder.

The worker respects `OCR_DEVICE`. CUDA uses the checkpoint's bfloat16 precision and requires native bfloat16 support. CPU uses float32 and may be slower. An explicit CUDA selection stays on CUDA or reports the error. The worker opens the uploaded image, then times RGB conversion, the original image-first `OCR:` chat template, processor and device transfer, autoregressive generation, prompt-token removal, decoding and final stripping. It passes `max_new_tokens=512`, `use_cache=False`, `temperature=1.5` and `min_p=0.1`. The loaded generation configuration has `do_sample=False`, so Transformers ignores the two sampling-only parameters. Model setup, warm-up, transport, KHCWER and worker shutdown are outside the measurement.

The worker stays loaded after recognition and exits at app shutdown. Only the text and elapsed time return to the app. The local CUDA smoke test verified all 293 LoRA layers and ran on a GeForce RTX 3050 Laptop GPU with 6 GB of VRAM. Predictions and timings may differ across hardware and inference runtimes. Exact parity with the teammate's Unsloth runtime remains unverified.

## Fine-tuned Netra-OCR setup

From the demo folder, create its isolated CPU environment:

```powershell
python -m venv .venv-netra-ft
.\.venv-netra-ft\Scripts\python.exe -m pip install -r requirements-netra-ft.txt
```

Keep `encoder.onnx`, `decoder_step.onnx`, `vocab.json` and `netra-model.json` directly inside `models/netra_ft/`. The adapter checks the bundle identity, file sizes and all three manifest SHA-256 digests. The worker passes this folder directly to Netra-OCR 1.4.0 and verifies both ONNX sessions use CPUExecutionProvider with the official greedy decoder. The baseline uses its separate Netra-OCR 1.1.0 environment and remains independent.

Recognition time covers RGB conversion and the runtime's preprocessing, encoder, autoregressive decoding, vocabulary and text cleanup. Bundle verification, ONNX session creation, warm-up, image transport, worker shutdown and KHCWER scoring are outside the timer. The app closes and waits for the worker after each run. Comparisons on a configuration that mixes CPU and GPU models are per-image demo timings.

## Layout

- app.py contains the Streamlit interface.
- config.py contains local artifact paths and device configuration.
- inference/ contains the registry and model-specific adapters.
- evaluation/metrics.py wraps the unmodified local KHCWER checkout.
- models/ holds existing artifact packages and placeholders. Netra weights use the normal Hugging Face cache.
- tests/ contains real inference, upstream parity and Streamlit AppTest checks.

## Windows setup

Use Python 3.11 and activate the existing environment if available. Run the following from this folder.

```powershell
conda activate general_env
python -m pip install -r requirements.txt
python -m venv --system-site-packages .venv-netra
.\.venv-netra\Scripts\python.exe -m pip install -r requirements-netra.txt
streamlit run app.py
```

If the Streamlit executable is outside PATH, use `python -m streamlit run app.py`. The server binds to localhost. Use the CPU or CUDA wheel compatible with your environment when installing PyTorch. Windows testing used PyTorch 2.13.0+cu130, Streamlit 1.59.2 and Tesseract 5.5.3. Existing dependencies were reused.

The Netra subprocess uses Pillow 10.4 while the main app keeps Pillow 12.3. Set `NETRA_PYTHON` to a different Netra environment's Python executable if needed. The first recognition needs Hugging Face access. Later runs reuse the downloaded weights, and `HF_HUB_OFFLINE=1` can be set after the cache is populated. The persistent worker loads and warms the official predictor before accepting timed requests. Editing ground truth only recalculates the scores.

## Recognition timing

The on-screen time covers model-specific preprocessing, recognition and decoding for one image. It excludes imports, model loading, warm-up, lock waits, worker transport, rendering and KHCWER. CRNN measures from grayscale conversion through greedy decoding. Netra measures from opening the transported PNG through its official beam decode. Netra and CRNN synchronize CUDA at both boundaries when using CUDA. Paddle synchronizes its CUDA forward interval when configured for GPU. Stage 10 adds its separate CPU reranking interval.

On Windows, the Tesseract adapter uses the C API from the installed executable's sibling libtesseract-5.dll and libleptonica-6.dll. It initializes OEM 1, PSM 13 and the custom language once. Timing covers PNG preparation, Leptonica decoding, image submission, OCR and UTF-8 extraction with the existing suffix cleanup. Three validation lines matched the original CLI exactly. If those DLLs or engine initialization are unavailable, the working CLI is retained and Recognition Time shows N/A. No installation beyond the current Windows distribution is required.

The comparison and **Single Model Testing** share one lazy process-wide model manager. Select and upload independently in the single-model section, then click **Recognize Selected Model**. Ground-truth edits rescore only the corresponding result. Comparison and single-model results each track their own image, and single-model results also track the model selection.

The manager loads and warms each requested model once, serializes inference across Streamlit sessions, and retains models between requests. It closes workers and native engines on normal app shutdown. A worker that exits can be recreated on the next explicit request. Model device settings stay as configured, so using all models can require more free memory than the previous per-request loading design. On a memory-constrained machine use Single Model Testing for the models you need. Restart Streamlit to release resident memory before a different testing session.

Terminal INFO logs distinguish cold initialization, weight/session loading, warm-up, recognition and total request time. Optional memory profiling uses `OCR_PROFILE_MEMORY=1` before launching Streamlit, reports process-tree RSS with `psutil` if installed, and reports device-wide VRAM with `nvidia-smi` when present. Both memory sampling and warm-up stay outside the displayed recognition latency.

For a formal latency comparison use the same images, batch size one and the same hardware. Set `OCR_DEVICE=cpu`, `NETRA_DEVICE=cpu` and `PPOCR_DEVICE=cpu` before launch for a CPU comparison. Compare CPU runs separately from GPU runs. Warm each recognizer, repeat measurements and report the median, optionally with the mean. Keep each model's own input dimensions and decoding settings. A single display value is an individual measurement.

Install Tesseract 5 separately and make sure `tesseract --version` works. To set a custom executable or force CPU inference, set these before starting the app.

```powershell
$env:TESSERACT_EXE = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
$env:OCR_DEVICE = 'cpu'
streamlit run app.py
```

Edit config.py if the artifact locations differ. Keep each CRNN checkpoint alongside its matching config and architecture. Open the local URL printed by Streamlit. Upload a JPEG or PNG and click **Recognize All Models**. Failed or unavailable models appear with their status and reason. Editing ground truth updates all successful predictions' scores without running OCR again. Changing or removing the image clears saved results. A new button click starts a fresh run. Blank ground truth displays N/A.

## KHCWER

The local checkout is commit `17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3`. The wrapper calls the original normalizer and scoring functions, with KhmerCut 0.2.0, Levenshtein 0.28.0, RapidFuzz 4.0.1, python-crfsuite 0.9.12 and pandas 3.0.3 as pinned in requirements.txt. The UI sends literal strings directly to the scoring pipeline. Pandas missing-value interpretation applies to CSV inputs upstream and does not apply to text entered in the UI. The app converts the ratios to percent once and rounds display to two decimals. Both empty strings score zero in the upstream functions. The upstream sample CSV uses commas in the header and tabs in the rows. The parity test checks the literal upstream file and also the six rows as a repaired fixture.

## Verification and troubleshooting

```powershell
$env:OCR_DEVICE = 'cpu'
python -X utf8 -m unittest discover -s tests -v
```

Test coverage includes three saved-prediction matches for the fine-tuned CRNN (using NFC for comparison with historical CSV output), real Khmer predictions from Netra and Tesseract, KHCWER CLI parity, and Streamlit AppTest checks for multi-model runs, JPEG and PNG uploads, ground-truth edits, failed models, and unavailable models. The Netra test requires the isolated environment and a downloaded checkpoint or network access. AppTest checks widget and Unicode values through the Python interface. Khmer glyph shaping depends on the browser's installed fonts.

Use the terminal traceback to investigate a failed inference. Verify the selected folder and filename when the registry reports missing artifacts. If CUDA fails, relaunch with OCR_DEVICE set to cpu. A valid input should contain one cropped line and fit the upload limit of 20 MB and 20 megapixels. For Tesseract errors, check `tesseract --list-langs --tessdata-dir models/tesseract` and confirm it lists khm_handwriting.

To integrate another team model, place its files in the reserved directory, implement load_model and predict in its adapter, add required files and imports to the registry entry and clear its blocked flag after testing. Keep model-specific preprocessing in that adapter and use the shared scoring function for all OCR outputs.
