"""Load the fine-tuned PaddleOCR-VL adapter and run OCR on individual images."""

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor
from unsloth import FastVisionModel


MODEL_ID = "LeangChhay/paddleOCR_VL_khmer_handwritting"
BASE_MODEL_ID = "unsloth/PaddleOCR-VL"

_model: Any = None
_tokenizer: Any = None
_processor: Any = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _load_model() -> None:
    global _model, _tokenizer, _processor

    if _model is not None:
        return

    _model, _tokenizer = FastVisionModel.from_pretrained(
        MODEL_ID,
        load_in_4bit=False,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    FastVisionModel.for_inference(_model)
    _processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
    )


def run_ocr(image_path: str | Path, max_new_tokens: int = 512) -> str:
    """Run OCR for an image and return decoded text without special tokens."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")

    _load_model()

    with Image.open(path) as source_image:
        image = source_image.convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "OCR:"},
            ],
        }
    ]
    text_prompt = _processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _processor(
        image,
        text_prompt,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(_device)

    with torch.inference_mode():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=False,
            temperature=1.5,
            min_p=0.1,
        )

    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    result = _tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0]
    return result.strip()
