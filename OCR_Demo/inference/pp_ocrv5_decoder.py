"""Reconstructed Stage 10 scoring. Visual paths remain separate from LM scores."""
# Standard library helpers for math and caching.
import math
from functools import lru_cache

import numpy as np


# Interpolated character n-gram language model over stored counts.
class CharacterLM:
    # Initialize counts, totals and vocabulary size from model data.
    def __init__(self, data, characters):
        self.counts = data["counts"]
        self.total = {key: sum(row.values()) for key, row in self.counts.items()}
        self.order = data["order"]
        self.smoothing = data["smoothing"]
        self.vocab_size = len(set(self.counts[""]) | set(characters)) + 1
        self.probability = lru_cache(maxsize=65536)(self.probability)

    # Return the smoothed probability of a character in context.
    def probability(self, context, char):
        row = self.counts.get(context, {})
        total = self.total.get(context, 0)
        # Base unigram distribution with add-one smoothing.
        if not context:
            return (row.get(char, 0) + 1) / (total + self.vocab_size)
        prior = self.probability(context[1:], char)
        return (row.get(char, 0) + self.smoothing * prior) / (total + self.smoothing)

    # Return the log-probability of the next character.
    def step(self, prefix, char):
        return math.log(self.probability(prefix[-(self.order - 1):], char))

    # Return the summed log-probability of a full string.
    def score(self, text):
        return sum(self.step(text[:i], char) for i, char in enumerate(text))


# Generate CTC beam candidates using the forward LM.
def candidates(probabilities, characters, spec, forward):
    neg = -math.inf
    logp = np.log(np.maximum(probabilities, 1e-30))
    beams = {(): (0., neg, 0., "")}
    # Extend beams across time steps.
    for row in logp:
        top = np.argsort(-row, kind="stable")[:spec["topk"]]
        ids = {int(i) for i in top if i}
        nxt = {}

        # Accumulate blank and non-blank path scores for a prefix.
        def add(key, lm, text, blank=neg, nonblank=neg):
            if blank == neg and nonblank == neg:
                return
            a, b, _, _ = nxt.get(key, (neg, neg, lm, text))
            nxt[key] = (float(np.logaddexp(a, blank)), float(np.logaddexp(b, nonblank)), lm, text)

        # Expand blank, repeated-character and new-character transitions.
        for prefix, (pb, pn, lm, text) in beams.items():
            total = float(np.logaddexp(pb, pn))
            add(prefix, lm, text, blank=total + row[0])
            for c in sorted(ids | ({prefix[-1]} if prefix else set())):
                previous = bool(prefix and c == prefix[-1])
                if previous:
                    add(prefix, lm, text, nonblank=pn + row[c])
                source = pb if previous else total
                if source != neg:
                    char = characters[c]
                    add(prefix + (c,), lm + forward.step(text, char), text + char,
                        nonblank=source + row[c])

        # Rank expanded beams and keep the configured beam width.
        def rank(item):
            key, (pb, pn, lm, text) = item
            value = float(np.logaddexp(pb, pn)) + spec["alpha"] * lm + spec["beta"] * len(text)
            return -value, key

        beams = dict(sorted(nxt.items(), key=rank)[:spec["beam"]])
    return [(text, float(np.logaddexp(pb, pn)), lm) for pb, pn, lm, text in beams.values()]


# Segment Khmer text into words using PyICU when available.
def _pyicu_words(text):
    import icu

    value = icu.UnicodeString(text)
    breaker = icu.BreakIterator.createWordInstance(icu.Locale("km_KH"))
    breaker.setText(value)
    words = []
    start = breaker.first()
    # Iterate word-break boundaries and keep non-blank tokens.
    for end in breaker:
        word = str(value[start:end])
        if word.strip():
            words.append(word)
        start = end
    return words


# Load the Windows ICU DLL and configure break-iterator bindings.
@lru_cache(maxsize=1)
def _windows_icu():
    from ctypes import WinDLL, c_void_p, c_int32, c_char_p, POINTER, c_uint16

    icu = WinDLL("icu.dll")
    icu.ubrk_open.argtypes = [c_int32, c_char_p, POINTER(c_uint16), c_int32, POINTER(c_int32)]
    icu.ubrk_open.restype = c_void_p
    # Configure break-iterator function signatures.
    for name in ("ubrk_first", "ubrk_next", "ubrk_close"):
        function = getattr(icu, name)
        function.argtypes = [c_void_p]
        function.restype = None if name == "ubrk_close" else c_int32
    return icu


# Split text into words via PyICU or the Windows ICU fallback.
def words(text):
    try:
        return _pyicu_words(text)
    except ModuleNotFoundError as error:
        if error.name != "icu":
            raise
    from ctypes import c_uint16, c_int32, byref

    icu = _windows_icu()
    encoded = text.encode("utf-16-le")
    buffer = (c_uint16 * max(1, len(encoded) // 2))()
    # Copy UTF-16 text into the ICU buffer.
    if encoded:
        from ctypes import memmove
        memmove(buffer, encoded, len(encoded))
    status = c_int32(0)
    iterator = icu.ubrk_open(1, b"km_KH", buffer, len(encoded) // 2, byref(status))
    # Abort if ICU could not create a break iterator.
    if not iterator or status.value > 0:
        raise RuntimeError(f"ICU Khmer segmentation failed ({status.value}).")
    try:
        tokens = []
        start = icu.ubrk_first(iterator)
        end = icu.ubrk_next(iterator)
        # Walk break boundaries and collect non-blank tokens.
        while end != -1:
            token = encoded[2*start:2*end].decode("utf-16-le")
            if token.strip():
                tokens.append(token)
            start, end = end, icu.ubrk_next(iterator)
        return tokens
    finally:
        icu.ubrk_close(iterator)


# Average unigram log-probability over the words in a text.
def word_score(text, unigrams):
    tokens = words(text)
    denominator = sum(unigrams.values()) + len(unigrams) + 1
    return sum(math.log((unigrams.get(word, 0) + 1) / denominator) for word in tokens) / max(1, len(tokens))


# Combine all Stage 10 score terms and sort candidates.
def rerank(pool, steps, spec, reverse, unigrams, neural_scores):
    scored = []
    # Compute weighted score terms for every candidate.
    for (text, visual, forward), (gru_f, gru_r) in zip(pool, neural_scores, strict=True):
        length = max(1, len(text))
        terms = {
            "visual": visual / steps,
            "forward": spec["alpha"] * forward / length,
            "length": spec["beta"] * len(text) / steps,
            "word": spec["gamma"] * word_score(text, unigrams),
            "reverse": spec["reverse"] * reverse.score(text[::-1]) / length,
            "gru_forward": spec["neural_forward"] * float(gru_f),
            "gru_reverse": spec["neural_reverse"] * float(gru_r),
        }
        total = sum(terms.values())
        # Reject non-finite totals.
        if not math.isfinite(total):
            raise ValueError("Nonfinite Stage 10 candidate score")
        scored.append((total, text, terms))
    return sorted(scored, key=lambda row: (-row[0], row[1]))
