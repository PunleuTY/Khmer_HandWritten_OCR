"""Shared CER/WER metrics, used identically for every model.

Scoring follows KHCWER (github.com/keosaly/KHCWER, commit 17e44f0), the team's common evaluator:
  - both texts go through KHCWER's `clean_and_normalize`
    (្ត→្ដ, all whitespace removed, Khmer syllable reordering, NFC)
  - CER = Levenshtein(chars) / max(len(gt), len(pred))           per line
  - WER = Levenshtein(khmercut words) / max(#gt words, #pred words) per line
  - a split's CER / WER = mean of the per-line values

KHCWER has no license file, so it is not copied here: clone it into third_party/KHCWER
(git-ignored) with  bash evaluation/setup_khcwer.sh
"""
import re
import sys
import unicodedata
from pathlib import Path

import khmercut
import Levenshtein

KHCWER_DIR = Path(__file__).resolve().parents[1] / "third_party" / "KHCWER"
sys.path.insert(0, str(KHCWER_DIR))
try:
    from khmer_norm import clean_and_normalize  # noqa: E402
except ImportError as e:
    raise ImportError(f"KHCWER not found at {KHCWER_DIR}. Run: bash evaluation/setup_khcwer.sh") from e

KHMER = re.compile(r"[\u1780-\u17FF\u19E0-\u19FF]")
LATIN = re.compile(r"[A-Za-z]")


# ---- label cleaning (used by data/prepare.py; NOT the scoring normalization) ----
def normalize(text) -> str:
    """NFC, drop zero-width chars, collapse whitespace. Keeps spaces, so training labels stay intact."""
    text = "" if text is None or (isinstance(text, float)) else str(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    return re.sub(r"\s+", " ", text).strip()


def script_of(text: str) -> str:
    """khmer / latin / mixed / other, from the characters in the label."""
    k, l = bool(KHMER.search(text)), bool(LATIN.search(text))
    return "mixed" if k and l else "khmer" if k else "latin" if l else "other"


# ---- KHCWER scoring ----
def khcwer_normalize(text) -> str:
    text = "" if text is None or isinstance(text, float) else str(text)
    return clean_and_normalize(text) or ""


def calculate_cer(gt_text: str, ocr_text: str) -> float:
    """KHCWER calculate_cer, on already-normalized text."""
    if gt_text == ocr_text:
        return 0.0
    return Levenshtein.distance(gt_text, ocr_text) / max(len(gt_text), len(ocr_text))


def calculate_wer(gt_words: list, ocr_words: list) -> float:
    """KHCWER calculate_wer, on khmercut tokens of normalized text."""
    gt_words = [clean_and_normalize(w) for w in gt_words]
    ocr_words = [clean_and_normalize(w) for w in ocr_words]
    if gt_words == ocr_words:
        return 0.0
    gt_str, ocr_str = " ".join(gt_words), " ".join(ocr_words)
    return Levenshtein.distance(gt_str.split(), ocr_str.split()) / max(len(gt_words), len(ocr_words))


def line_scores(pred, ref) -> dict:
    """Per-line KHCWER scores, plus the normalized / segmented texts for error analysis."""
    p, r = khcwer_normalize(pred), khcwer_normalize(ref)
    pw, rw = khmercut.tokenize(p), khmercut.tokenize(r)
    return {"gt_norm": r, "pred_norm": p, "gt_segmented": rw, "pred_segmented": pw,
            "cer": calculate_cer(r, p), "wer": calculate_wer(rw, pw), "exact": p == r}


def corpus_scores(preds: list, refs: list) -> dict:
    """Mean per-line CER / WER and exact-line match over a set of lines."""
    rows = [line_scores(p, r) for p, r in zip(preds, refs)]
    n = max(len(rows), 1)
    return {"n": len(rows),
            "cer": sum(x["cer"] for x in rows) / n,
            "wer": sum(x["wer"] for x in rows) / n,
            "line_acc": sum(x["exact"] for x in rows) / n}
