"""Demo: upload a handwritten Khmer line image -> recognized text.
Compares the pretrained Netra-OCR baseline with our fine-tuned model.

streamlit run demo/app.py
"""
import os
import time
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Fine-tuned ONNX bundles (from models/netra/run_all.sh, or downloaded from Hugging Face).
FT_BUNDLES = {
    "NetraOCR-FT, gold + public (ours)": Path(os.environ.get("NETRA_FT_ALL", ROOT / "weights" / "netra_ft_all" / "recognition")),
    "NetraOCR-FT, gold only (ours)": Path(os.environ.get("NETRA_FT_GOLD", ROOT / "weights" / "netra_ft_gold" / "recognition")),
}


@st.cache_resource
def load_models():
    from netra_ocr.inference import Recognizer
    from netra_ocr.models import source
    models = {"Netra-OCR pretrained (baseline)": Recognizer(source("ar"), device="cpu")}
    for name, bundle in FT_BUNDLES.items():
        if bundle.is_dir():
            models[name] = Recognizer(str(bundle), device="cpu")
    return models


st.set_page_config(page_title="Khmer Handwritten OCR", layout="centered")
st.title("Khmer handwritten line recognition")
st.caption("Upload one cropped handwritten text line (Khmer, Latin or mixed).")

models = load_models()
if len(models) == 1:
    st.warning("No fine-tuned bundle found in weights/; showing the baseline only.")

up = st.file_uploader("Line image", type=["png", "jpg", "jpeg", "bmp", "webp"])
if up:
    img = Image.open(up).convert("RGB")
    st.image(img, use_container_width=True)
    for name, rec in models.items():
        t0 = time.perf_counter()
        out = rec(img)
        ms = (time.perf_counter() - t0) * 1000
        st.subheader(name)
        st.code(out.text or "(empty)", language=None)
        st.caption(f"confidence {out.confidence:.2f} · {ms:.0f} ms")
