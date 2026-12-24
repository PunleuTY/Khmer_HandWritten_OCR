"""Use the checked-in KHCWER implementation without triggering its CSV script."""
import ast
from functools import lru_cache
from threading import Lock

from config import KHCWER_DIR

_LOCK = Lock()

@lru_cache(maxsize=1)
def _reference():
    import khmercut
    import Levenshtein

    normalizer = KHCWER_DIR / "khmer_norm.py"
    source = KHCWER_DIR / "find_cer_wer.py"
    namespace = {"Levenshtein": Levenshtein}
    exec(compile(normalizer.read_text(encoding="utf-8-sig"), str(normalizer), "exec"), namespace)
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"calculate_cer", "calculate_wer"}]
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace, khmercut.tokenize

def calculate_metrics(ground_truth: str, prediction: str) -> dict[str, float]:
    """Return percentages. Inputs are literal strings from the UI, not CSV fields."""
    with _LOCK:
        reference, tokenize = _reference()
        normalize = reference["clean_and_normalize"]
        gt, ocr = normalize(ground_truth), normalize(prediction)
        gt_words, ocr_words = tokenize(gt), tokenize(ocr)
        return {"cer": 100 * reference["calculate_cer"](gt, ocr),
                "wer": 100 * reference["calculate_wer"](gt_words, ocr_words)}
