"""Local PaddleOCR-VL with the team's LoRA adapter and original OCR prompt."""

# Standard library helpers for files, JSON, environment and timing.
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Project config and shared inference helpers.
from config import DEVICE, PADDLEOCR_VL_DIR, PADDLEOCR_VL_PYTHON
from .result import PredictionResult
from .worker import Worker, serve
from utils.model_download import resolve_model, source_status

# Bundle locations and model identifiers.
BASE = Path(os.environ.get("OCR_VL_BASE_BUNDLE", PADDLEOCR_VL_DIR / "base_model"))
ADAPTER = Path(os.environ.get("OCR_VL_ADAPTER_BUNDLE", PADDLEOCR_VL_DIR / "adapter"))
BASE_ID = "unsloth/PaddleOCR-VL"
ADAPTER_NAME = "khmer_handwriting"
# Expected processor, base model and adapter files.
PROCESSOR_FILES = (
    "added_tokens.json", "chat_template.jinja", "image_processing_paddleocr_vl.py",
    "preprocessor_config.json", "processing_paddleocr_vl.py", "processor_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
)
BASE_FILES = PROCESSOR_FILES + (
    "config.json", "generation_config.json", "configuration_paddleocr_vl.py",
    "modeling_paddleocr_vl.py", "model.safetensors",
)
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", *PROCESSOR_FILES)
GENERATION = dict(max_new_tokens=512, use_cache=False, temperature=1.5, min_p=0.1)


# Check bundle files, safetensors headers and expected payload sizes.
def check_files():
    # Verify all base and adapter files exist and are non-empty.
    for directory, names in ((BASE, BASE_FILES), (ADAPTER, ADAPTER_FILES)):
        for name in names:
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty PaddleOCR-VL file: {path}")
    # Validate safetensors headers and payload lengths.
    for path in (BASE / "model.safetensors", ADAPTER / "adapter_model.safetensors"):
        size = path.stat().st_size
        with path.open("rb") as file:
            prefix = file.read(64)
            header_length = int.from_bytes(prefix[:8], "little")
            # Reject Git LFS pointer files.
            if prefix.startswith(b"version https://git-lfs.github.com/"):
                raise RuntimeError(f"Git LFS pointer instead of weights: {path}")
            # Validate the header length against the file size.
            if not 0 < header_length < min(100_000_000, size - 8):
                raise RuntimeError(f"Invalid or incomplete safetensors file: {path}")
            file.seek(8)
            # Parse header and compute the expected data endpoint.
            try:
                header = json.loads(file.read(header_length))
                end = max(info["data_offsets"][1] for name, info in header.items() if name != "__metadata__")
            except (ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
                raise RuntimeError(f"Invalid safetensors header: {path}") from error
            if 8 + header_length + end != size:
                raise RuntimeError(f"Incomplete safetensors payload: {path}")


# Report whether the dedicated environment, device and bundles are ready.
def availability():
    packages = PADDLEOCR_VL_PYTHON.parent.parent / "Lib" / "site-packages"
    required = ("peft", "accelerate", "transformers", "einops", "sentencepiece", "google/protobuf/runtime_version.py")
    # Check isolated interpreter and required packages.
    if not PADDLEOCR_VL_PYTHON.is_file() or any(not (packages / name).exists() for name in required):
        return False, "Set up .venv-paddleocr-vl with requirements-paddleocr-vl.txt (see README)."
    # Validate configured device value.
    if DEVICE not in {"auto", "cpu", "cuda"} and not DEVICE.startswith("cuda:"):
        return False, f"PaddleOCR-VL does not support OCR_DEVICE={DEVICE}."
    ready, message = source_status("paddleocr_vl_base", BASE, BASE_FILES)
    # Check adapter files only when the base bundle is ready.
    return source_status("paddleocr_vl_adapter", ADAPTER, ADAPTER_FILES) if ready else (ready, message)


# Resolve both bundles and start the isolated worker.
def load_model():
    base = resolve_model("paddleocr_vl_base", BASE, BASE_FILES)
    adapter = resolve_model("paddleocr_vl_adapter", ADAPTER, ADAPTER_FILES)
    return Worker(PADDLEOCR_VL_PYTHON, "inference.paddleocr_vl",
                  env=dict(os.environ, OCR_VL_BASE_BUNDLE=str(base), OCR_VL_ADAPTER_BUNDLE=str(adapter)))


# Send image bytes to the worker and wrap the result.
def predict(image_bytes, worker):
    response = worker.request(image_bytes)
    return PredictionResult(response["text"], response["recognition_seconds"])


# Worker entry point: load the base model + LoRA adapter and return callback.
def initialize():
    # Force offline single-backend loading.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    import torch
    from PIL import Image, UnidentifiedImageError
    from peft import PeftConfig, PeftModel, get_peft_model_state_dict
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    # Verify files and check that checkpoints contain tensors.
    check_files()
    for path in (BASE / "model.safetensors", ADAPTER / "adapter_model.safetensors"):
        try:
            with safe_open(path, framework="pt", device="cpu") as checkpoint:
                if not checkpoint.keys():
                    raise ValueError("No tensors")
        except Exception as error:
            raise RuntimeError(f"Invalid or incomplete checkpoint {path}: {error}") from error
    # Select device and required dtype.
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
            raise RuntimeError(f"PaddleOCR-VL requires a working CUDA device for OCR_DEVICE={DEVICE}.")
        torch.cuda.set_device(device if device.index is not None else 0)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("The selected GPU lacks native bfloat16 support for this checkpoint. Set OCR_DEVICE=cpu.")
        dtype = torch.bfloat16
    elif device.type == "cpu":
        dtype = torch.float32
    else:
        raise RuntimeError(f"Unsupported PaddleOCR-VL device: {device}")

    # Load the local base model and validate its weights.
    base_model, loading = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, trust_remote_code=True, use_safetensors=True,
        attn_implementation="eager", dtype=dtype, device_map={"": str(device)},
        output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Local PaddleOCR-VL base checkpoint does not match its architecture: {loading}")

    # Load and validate the LoRA adapter configuration.
    config = PeftConfig.from_pretrained(ADAPTER, local_files_only=True)
    if config.base_model_name_or_path != BASE_ID or config.peft_type != "LORA":
        raise RuntimeError("Unexpected PaddleOCR-VL LoRA configuration or base model.")
    config.base_model_name_or_path = str(BASE)
    model = PeftModel.from_pretrained(
        base_model, ADAPTER, config=config, adapter_name=ADAPTER_NAME,
        local_files_only=True, is_trainable=False,
    ).eval()
    active = model.get_model_status()
    # Ensure the adapter is active on all adapted layers.
    if active.enabled is not True or active.active_adapters != [ADAPTER_NAME]:
        raise RuntimeError("The Khmer handwriting LoRA adapter is not active on every adapted layer.")
    loaded = get_peft_model_state_dict(model, adapter_name=ADAPTER_NAME)
    # Compare loaded LoRA tensors against the adapter checkpoint.
    with safe_open(ADAPTER / "adapter_model.safetensors", framework="pt", device="cpu") as checkpoint:
        if set(checkpoint.keys()) != set(loaded):
            raise RuntimeError("The attached LoRA parameter names differ from the adapter checkpoint.")
        for name, parameter in loaded.items():
            if not torch.equal(parameter.detach().cpu(), checkpoint.get_tensor(name).to(parameter.dtype)):
                raise RuntimeError(f"LoRA parameter was not loaded correctly: {name}")
    del loaded

    # Load processor and tokenizer and ensure matching vocabularies.
    processor = AutoProcessor.from_pretrained(BASE, local_files_only=True, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER, local_files_only=True, trust_remote_code=True)
    if processor.tokenizer.get_vocab() != tokenizer.get_vocab():
        raise RuntimeError("The base processor and LoRA output tokenizer have different vocabularies.")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]

    # Run one OCR generation with the configured prompt and settings.
    def generate(image, settings):
        rgb = image.convert("RGB")
        prompt = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(rgb, prompt, add_special_tokens=False, return_tensors="pt").to(device)
        # Generate under inference mode and decode only new tokens.
        with torch.inference_mode():
            ids = model.generate(**inputs, **settings)
        generated = ids[:, inputs["input_ids"].shape[1]:].cpu()
        return tokenizer.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True,
        )[0].strip()

    # Warm up and log readiness.
    generate(Image.new("RGB", (112, 56), "white"), {**GENERATION, "max_new_tokens": 1})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"PaddleOCR-VL ready on {device}, {dtype}, {active.num_adapter_layers} LoRA layers, "
          f"do_sample={model.generation_config.do_sample}, {GENERATION}", file=sys.stderr, flush=True)

    # Decode one uploaded image and return text with timing.
    def recognize(payload):
        try:
            with Image.open(io.BytesIO(payload)) as incoming:
                incoming.load()
                # Synchronize GPU work before timing.
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter()
                text = generate(incoming, GENERATION)
                # Synchronize GPU work before recording duration.
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                seconds = perf_counter() - start
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Could not open PaddleOCR-VL input image: {error}") from error
        except torch.OutOfMemoryError as error:
            raise RuntimeError(f"PaddleOCR-VL ran out of memory on {device}: {error}") from error
        return {"text": text, "recognition_seconds": seconds}

    return recognize


# Run as a persistent worker when invoked as a module.
if __name__ == "__main__":
    serve(initialize)
