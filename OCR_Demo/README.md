# Khmer Handwritten OCR

Local Streamlit demo for the Year 4 Computer Vision final project. Upload one cropped handwritten line, optionally enter its transcription and click **Recognize All Models**. Results appear in registry order as each recognizer finishes. The comparison table shows KHCWER scores and recognition times for that image. Inputs stay local.

## Model availability

| Option | Status | Files and behavior |
|---|---|---|
| Netra-OCR (Zero-shot Baseline) | Tested | Official Netra-OCR 1.1.0 line recognition, autoregressive decoding with beam width 3. The checkpoint automatically downloads and caches. |
| Fine-tuned CRNN | Hub snapshot | Downloads the Experiment 2 checkpoint, config and vocabulary. The author architecture is included in the demo. |
| Fine-tuned Tesseract | Hub snapshot | Downloads the custom traineddata and summary. Requires Tesseract 5, LSTM OEM 1 and PSM 13. |
| PP-OCRv5 Stage 10 | Tested on CPU | Uses the supplied training checkpoint and a reconstructed advanced decoder. |
| PaddleOCR-VL (LoRA Fine-tuned) | Tested on CUDA | Loads the supplied PaddleOCR-VL-0.9B base and Khmer handwriting adapter into an isolated PyTorch process. |
| Netra-OCR (Fine-tuned) | ONNX Runtime CPU | Gold + Public checkpoint `netra_ft_all-recognition` with greedy autoregressive decoding. |

The fine-tuned CRNN uses grayscale, bilinear resizing at height 64, proportional width rounded and limited to 16–1800, and pixels divided by 255. The width limits can compress or stretch a line. There is no batch padding for one image. The CPU and CUDA paths use the same preprocessing and decoder. Its pretrained model is attributed to [mengheang](https://huggingface.co/mengheang/khmer-handwritten-ocr) and released under CC BY-NC 4.0.

Netra uses `netra_ocr.recognition.recognize(..., beam_width=3, decoder="ar")` with the official preprocessing and vocabulary. The default checkpoint is `khmerocr_cluster_ar.pth` from [Darayut/khmer-text-recognition](https://huggingface.co/Darayut/khmer-text-recognition). The tested Hugging Face snapshot is `3c29a40302ee5d6baaf97b50c75ca0421683cd8b`. The API follows the repository default when downloading. Netra 1.4.0 uses a different decoder API without beam width, so the isolated environment is pinned to 1.1.0. Historical Netra evaluation artifacts were unavailable. The previous saved `original` results belong to the pretrained CRNN.

Tesseract has been verified with its custom language directory, its LSTM engine and PSM 13. The original Tesseract notebook was unavailable. The adapter sends a lossless PNG at the original resolution and strips CLI framing characters only. The summary's khmernormalizer setting could not be verified as inference postprocessing. Exact prediction parity with the author's Tesseract evaluation is unverified.

## PP-OCRv5 Stage 10

The app decodes the original upload bytes with OpenCV in BGR. It resizes to height 48 with stretch 1.5 and caps the width at 1536, normalizes pixels to −1 through 1, and pads with zeros on the right. The full CTC sequence goes to the decoder. The worker verifies the six selection hashes, source commit, patch, checkpoint keys and shapes, and 184-class dictionary order. It retains the NRTR head and loads the supplied training checkpoint.

The Paddle worker loads and warms up for each recognition run. PyTorch GRUs run on CPU in the app process and are released with the language-model data after Stage 10 finishes. This isolates the verified Windows DLL conflict. Recognition time adds Paddle preprocessing and forward time to parent decoding and reranking time. JSON transfer between the two is outside both intervals. The debug logger `inference.pp_ocrv5` at INFO reports CTC and GRU shapes and the winning contributions.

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

The worker inherits the existing PyTorch and torchvision wheels and pins the inference dependencies separately. It uses Transformers and PEFT directly on Windows. The app resolves the two Hub snapshots first and passes their directories to the worker. The worker loads the cached base architecture with eager attention, attaches the LoRA weights, verifies the active adapter and checks its tensors. It loads the processor from the base snapshot and the output tokenizer from the adapter snapshot.

The worker respects `OCR_DEVICE`. CUDA uses the checkpoint's bfloat16 precision and requires native bfloat16 support. CPU uses float32 and may be slower. An explicit CUDA selection stays on CUDA or reports the error. The worker opens the uploaded image, then times RGB conversion, the original image-first `OCR:` chat template, processor and device transfer, autoregressive generation, prompt-token removal, decoding and final stripping. It passes `max_new_tokens=512`, `use_cache=False`, `temperature=1.5` and `min_p=0.1`. The loaded generation configuration has `do_sample=False`, so Transformers ignores the two sampling-only parameters. Model setup, warm-up, transport, KHCWER and worker shutdown are outside the measurement.

The app waits for the worker to exit before moving on, releasing model parameters, tokenizer and processor RAM, and that process's GPU allocation. Only the text and elapsed time return to the app. The local CUDA smoke test verified all 293 LoRA layers and ran on a GeForce RTX 3050 Laptop GPU with 6 GB of VRAM. Predictions and timings may differ across hardware and inference runtimes. Exact parity with the teammate's Unsloth runtime remains unverified.

## Fine-tuned Netra-OCR setup

From the demo folder, create its isolated CPU environment:

```powershell
python -m venv .venv-netra-ft
.\.venv-netra-ft\Scripts\python.exe -m pip install -r requirements-netra-ft.txt
```

Fill the `netra_ft` entries in `model_sources.json` with the published repository, revision and remote paths corresponding to `encoder.onnx`, `decoder_step.onnx`, `vocab.json` and `netra-model.json`. The adapter checks the bundle identity, sizes and manifest SHA-256 digests. Netra-OCR 1.4.0 uses the official greedy decoder and CPUExecutionProvider. The baseline keeps its independent 1.1.0 runtime.

## Model sources and cache

Edit `model_sources.json` to set a repository and revision. Each `files` key is the filename the adapter expects. The value is its repository-relative filename, or an exact ZIP member path when `archive` is set. The current PP-OCRv5 archive contains all ten required Stage 10 files under `selected/`. The CRNN mapping aliases `crnn-ctc-ft.pth` to the adapter’s expected filename without converting the original safetensors weights. PaddleOCR-VL downloads only recognition files from the pinned base and LoRA snapshots. The Netra baseline’s informational entry is managed by its package.

The app resolves each model only when its turn begins. The defaults are `%USERPROFILE%\.cache\khmer-ocr-demo\hub` for Hub snapshots and `bundles` under the same cache for aliased or extracted files. Set `OCR_MODEL_CACHE` to another path outside the demo. For a fully cached run, set `HF_HUB_OFFLINE=1` before starting Streamlit. If the initial PaddleOCR-VL download stalls on Windows, set `HF_HUB_DISABLE_XET=1` before starting Streamlit to use the Hub's HTTPS transfer. An unavailable repository or an incomplete cache reports the affected model and lets the next recognizers run. Tokens, if required for private models, come from standard Hugging Face authentication.

The default is Hub mode. Set `OCR_MODEL_SOURCE=local` explicitly to troubleshoot against the original local assets. The demo retains those files until you decide to remove them. Hub mode needs the small CRNN `models/CRNN + CTC/khmer_ocr.py` architecture file and the external PaddleOCR source checkout, as above. Check cached inference before removing any original model files. Keep the runtime environments or recreate them with the documented commands.

Recognition time covers RGB conversion and the runtime's preprocessing, encoder, autoregressive decoding, vocabulary and text cleanup. Bundle verification, ONNX session creation, warm-up, image transport, worker shutdown and KHCWER scoring are outside the timer. The app closes and waits for the worker after each run. Comparisons on a configuration that mixes CPU and GPU models are per-image demo timings.

## Layout

- app.py contains the Streamlit interface.
- config.py contains local artifact paths and device configuration.
- inference/ contains the registry and model-specific adapters.
- evaluation/metrics.py wraps the unmodified local KHCWER checkout.
- model_sources.json and utils/model_download.py configure and resolve Hub bundles.
- models/CRNN + CTC/khmer_ocr.py supplies the CRNN architecture. Local artifact copies are optional in Hub mode.
- tests/ contains real inference, upstream parity and Streamlit AppTest checks.

## Windows setup

Use Python 3.11 and activate the existing environment if available. Run the following from this folder.

```powershell
conda activate general_env
python -m pip install -r requirements.txt
git clone https://github.com/keosaly/KHCWER.git KHCWER
git -C KHCWER checkout 17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3
python -m venv --system-site-packages .venv-netra
.\.venv-netra\Scripts\python.exe -m pip install -r requirements-netra.txt
streamlit run app.py
```

If the Streamlit executable is outside PATH, use `python -m streamlit run app.py`. The server binds to localhost. Use the CPU or CUDA wheel compatible with your environment when installing PyTorch. Windows testing used PyTorch 2.13.0+cu130, Streamlit 1.59.2 and Tesseract 5.5.3. Existing dependencies were reused.

The Netra subprocess uses Pillow 10.4 while the main app keeps Pillow 12.3. Set `NETRA_PYTHON` to a different Netra environment's Python executable if needed. The first recognition needs Hugging Face access. Later runs reuse the downloaded weights, and `HF_HUB_OFFLINE=1` can be set after the cache is populated. The persistent worker loads and warms the official predictor before accepting timed requests. Editing ground truth only recalculates the scores.

## Recognition timing

The on-screen time covers model-specific preprocessing, recognition and decoding for one image. It excludes imports, model loading, warm-up, lock waits, worker transport, rendering and KHCWER. CRNN measures from grayscale conversion through greedy decoding. Netra measures from opening the transported PNG through its official beam decode. Netra and CRNN synchronize CUDA at both boundaries when using CUDA. Paddle synchronizes its CUDA forward interval when configured for GPU. Stage 10 adds its separate CPU reranking interval.

On Windows, the Tesseract adapter uses the C API from the installed executable's sibling libtesseract-5.dll and libleptonica-6.dll. It initializes OEM 1, PSM 13 and the custom language once. Timing covers PNG preparation, Leptonica decoding, image submission, OCR and UTF-8 extraction with the existing suffix cleanup. Three validation lines matched the original CLI exactly. If those DLLs or engine initialization are unavailable, the working CLI is retained and Recognition Time shows N/A. No installation beyond the current Windows distribution is required.

The app loads, warms, runs and releases one recognizer at a time. A process-wide lock serializes model lifecycles across Streamlit sessions. Netra and Paddle workers close and are waited on, and Tesseract releases its native engine. The app drops references to CRNN, the CPU GRUs and the statistical language models, runs garbage collection and clears unused PyTorch CUDA allocator memory when CUDA is initialized. Framework libraries and device contexts can remain resident. Downloaded checkpoints stay on disk. Initialization, measured recognition and total request are separate terminal log values at INFO level.

For a formal latency comparison use the same images, batch size one and the same hardware. Set `OCR_DEVICE=cpu`, `NETRA_DEVICE=cpu` and `PPOCR_DEVICE=cpu` before launch for a CPU comparison. Compare CPU runs separately from GPU runs. Warm each recognizer, repeat measurements and report the median, optionally with the mean. Keep each model's own input dimensions and decoding settings. A single display value is an individual measurement.

Install Tesseract 5 separately and make sure `tesseract --version` works. To set a custom executable or force CPU inference, set these before starting the app.

```powershell
$env:TESSERACT_EXE = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
$env:OCR_DEVICE = 'cpu'
streamlit run app.py
```

On an existing installation, reuse the KHCWER checkout and working environments. Open the local URL printed by Streamlit. Upload a JPEG or PNG and click **Recognize All Models**. Failed or unavailable models appear with their status and reason. Editing ground truth updates all successful predictions' scores without running OCR again. Changing or removing the image clears saved results. A new button click starts a fresh run. Blank ground truth displays N/A.

## KHCWER

The local checkout is commit `17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3`. The wrapper calls the original normalizer and scoring functions, with KhmerCut 0.2.0, Levenshtein 0.28.0, RapidFuzz 4.0.1, python-crfsuite 0.9.12 and pandas 3.0.3 as pinned in requirements.txt. The UI sends literal strings directly to the scoring pipeline. Pandas missing-value interpretation applies to CSV inputs upstream and does not apply to text entered in the UI. The app converts the ratios to percent once and rounds display to two decimals. Both empty strings score zero in the upstream functions. The upstream sample CSV uses commas in the header and tabs in the rows. The parity test checks the literal upstream file and also the six rows as a repaired fixture.

## Verification and troubleshooting

Run the original local parity suite with its dataset and evaluation fixtures available. The separate download tests exercise the pinned cache behavior without network access.

```powershell
$env:OCR_MODEL_SOURCE = 'local'
$env:OCR_DEVICE = 'cpu'
python -X utf8 -m unittest discover -s tests -v
```

Test coverage includes three saved-prediction matches for the fine-tuned CRNN (using NFC for comparison with historical CSV output), real Khmer predictions from Netra and Tesseract, KHCWER CLI parity, and Streamlit AppTest checks for multi-model runs, JPEG and PNG uploads, ground-truth edits, failed models, and unavailable models. The Netra test requires the isolated environment and a downloaded checkpoint or network access. AppTest checks widget and Unicode values through the Python interface. Khmer glyph shaping depends on the browser's installed fonts.

Use the terminal traceback to investigate a failed inference. Check the repository ID, revision and full remote filename when the registry reports missing artifacts. An offline cache must contain every required file at the configured revision. If CUDA fails, relaunch with OCR_DEVICE set to cpu. A valid input should contain one cropped line and fit the upload limit of 20 MB and 20 megapixels. For Tesseract errors, run `tesseract --list-langs --tessdata-dir <resolved-folder>` with the cached snapshot or local model directory and confirm it lists khm_handwriting.

To integrate another team model, place its files in the reserved directory, implement load_model and predict in its adapter, add required files and imports to the registry entry and clear its blocked flag after testing. Keep model-specific preprocessing in that adapter and use the shared scoring function for all OCR outputs.
