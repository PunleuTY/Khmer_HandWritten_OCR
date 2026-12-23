"""Khmer handwritten text recognition (CRNN + CTC) + Khmer text-line detection, optional character language model.

Standalone: needs torch, numpy, pillow, safetensors; full pages also need torchvision and opencv-python
(+ python-doctr for scene photos).

    from khmer_ocr import KhmerOCR
    ocr = KhmerOCR(".")                       # folder with model.safetensors, line_detector.safetensors, config.json
    print(ocr.read("line.png"))               # one cropped text line (or word)
    for line in ocr.read_page("page.jpg"):   # handwritten or printed page: our line detector + recognition
        print(line["box"], line["text"])
    ocr.read_page("sign.jpg", photo=True)     # scene photo: docTR word detector grouped into lines

Recognition is greedy (the model on its own) by default; use_lm=True adds the character language model.
"""
# Standard-library imports.
import gzip
import json
import math
import os
import unicodedata
from collections import defaultdict

# Third-party imports.
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

# ---------------------------------------------------------------- text

# Character replacements for normalization.
_REPLACE = {
    "​": "", "‌": "", "‍": "", "﻿": "", "឴": "", "឵": "",
    "ឣ": "អ", "ឤ": "អា",
    "“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "…": "...",
}


# Normalize and whitespace-collapse text.
def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = "".join(_REPLACE.get(c, c) for c in text)
    return " ".join(text.split())


# ---------------------------------------------------------------- model

# Convolution + batch-norm + ReLU helper.
def _conv_bn(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


# Residual block used in the CNN backbone.
class _ResBlock(nn.Module):
    # Build the two-conv residual body.
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(_conv_bn(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    # Apply residual connection.
    def forward(self, x):
        return self.act(x + self.body(x))


# CRNN backbone with CNN, BiLSTM and CTC head.
class CRNN(nn.Module):
    """Input (B, 1, 64, W) grayscale in [0, 1]. Output (W/4, B, classes) log-probabilities."""

    # Build CNN, recurrent and output layers.
    def __init__(self, num_classes, hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            _conv_bn(1, 64), nn.MaxPool2d(2, 2),
            _conv_bn(64, 128), _ResBlock(128), nn.MaxPool2d(2, 2),
            _conv_bn(128, 256), _ResBlock(256), nn.MaxPool2d((2, 1)),
            _conv_bn(256, 384), _ResBlock(384), nn.MaxPool2d((2, 1)),
            nn.Conv2d(384, 512, (4, 1), bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, dropout=0.2)
        self.head = nn.Linear(2 * hidden, num_classes)

    # Run CNN, BiLSTM and log-softmax head.
    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)
        f, _ = self.rnn(f)
        return self.head(f).log_softmax(-1)


# ---------------------------------------------------------------- language model + beam search

# Character n-gram language model with interpolated discounting.
class CharLM:
    """Character 6-gram LM, interpolated absolute discounting. Loaded from char_lm.json.gz."""

    # Load model parameters and counts.
    def __init__(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        self.order, self.d, self.vocab = d["order"], d["discount"], d["vocab"]
        self.counts, self.ctx = d["counts"], d["ctx"]
        self.cache = {}

    # Return interpolated log-probability with caching.
    def logp(self, history, c):
        h = ("\x02" * (self.order - 1) + history)[-(self.order - 1):]
        key = (h, c)
        if key in self.cache:
            return self.cache[key]
        p = 1.0 / self.vocab
        for n in range(self.order):
            hh = h[len(h) - n:] if n else ""
            total, distinct = self.ctx.get(hh, (0, 0))
            if total:
                p = max(self.counts.get(hh + c, 0) - self.d, 0) / total + self.d * distinct / total * p
        lp = math.log(p)
        if len(self.cache) < 2_000_000:
            self.cache[key] = lp
        return lp


# Log-sum-exp helper for two values.
def _lse(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


# CTC prefix beam search with optional LM scoring.
def beam_search(logprobs, charset, lm=None, alpha=0.0, beta=0.0, beam=16, cand=8):
    """CTC prefix beam search; logprobs (T, C), blank = 0."""
    beams, lm_score = {"": (0.0, -math.inf)}, {"": 0.0}
    for row in logprobs:
        # Fast path when blank dominates.
        if row[0] > math.log(0.999):
            beams = {p: (_lse(b, nb) + row[0], -math.inf) for p, (b, nb) in beams.items()}
            continue
        top = np.argpartition(-row, cand)[:cand]
        nxt = defaultdict(lambda: [-math.inf, -math.inf])
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            e = nxt[prefix]
            e[0] = _lse(e[0], total + row[0])
            last = prefix[-1] if prefix else None
            for k in top:
                k = int(k)
                if k == 0 or row[k] < -12:
                    continue
                c = charset[k - 1]
                ext = prefix + c
                en = nxt[ext]
                if c == last:
                    e[1] = _lse(e[1], pnb + row[k])
                    en[1] = _lse(en[1], pb + row[k])
                else:
                    en[1] = _lse(en[1], total + row[k])
                if ext not in lm_score:
                    lm_score[ext] = lm_score[prefix] + (alpha * lm.logp(prefix, c) if lm else 0.0) + beta
        ranked = sorted(nxt.items(), key=lambda kv: _lse(*kv[1]) + lm_score[kv[0]], reverse=True)[:beam]
        beams = {p: tuple(v) for p, v in ranked}
    end = (lambda p: alpha * lm.logp(p, "\x03")) if lm else (lambda p: 0.0)
    return max(beams, key=lambda p: _lse(*beams[p]) + lm_score[p] + end(p))


# Greedy CTC decoding.
def greedy(logprobs, charset):
    out, prev = [], 0
    for i in logprobs.argmax(-1).tolist():
        if i != prev and i != 0:
            out.append(charset[i - 1])
        prev = i
    return "".join(out)


# ---------------------------------------------------------------- page layout

# Group word boxes into text lines.
def group_lines(boxes, overlap=0.5, gap=2.5):
    """Group detected word boxes (x0, y0, x1, y1) into text lines, returned in reading order."""
    lines = []
    # Attach each box to the best matching line.
    for b in sorted(boxes, key=lambda b: b[0]):
        h = b[3] - b[1]
        best, best_ov = None, overlap
        for line in lines:
            last = line[-1]
            lh = last[3] - last[1]
            ov = (min(b[3], last[3]) - max(b[1], last[1])) / max(1e-6, min(h, lh))
            dx = b[0] - last[2]
            if ov >= best_ov and -0.5 * min(h, lh) <= dx <= gap * max(h, lh):
                best, best_ov = line, ov
        if best is None:
            lines.append([b])
        else:
            best.append(b)
    merged = [(min(b[0] for b in l), min(b[1] for b in l), max(b[2] for b in l), max(b[3] for b in l)) for l in lines]
    return reading_order(merge_overlapping(merged, 0.6))


# Merge overlapping boxes representing fragments or split lines.
def merge_overlapping(boxes, min_overlap=0.3):
    """Merge boxes that overlap by at least `min_overlap` of the smaller box (fragments of tall letters, split lines)."""
    boxes = list(boxes)
    merged = True
    # Repeat pairwise merges until stable.
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                if ix * iy >= min_overlap * max(small, 1e-6):
                    boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


# Sort boxes row by row, left to right.
def reading_order(boxes):
    rows = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        cy, h = (b[1] + b[3]) / 2, b[3] - b[1]
        # Group boxes with vertically aligned centers into one row.
        if rows and abs(cy - rows[-1][0]) < 0.5 * min(h, rows[-1][1]):
            rows[-1][2].append(b)
        else:
            rows.append([cy, h, [b]])
    return [b for _, _, row in rows for b in sorted(row, key=lambda b: b[0])]


# ---------------------------------------------------------------- line detector

# ImageNet normalization constants for the detector.
_MEAN, _STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


# Feature-pyramid network predicting text-line regions.
class LineNet(nn.Module):
    """ResNet-18 + small feature pyramid; output (1/2 resolution): probability of the middle band of a text line."""

    # Build ResNet backbone, lateral layers and fusion head.
    def __init__(self):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, 96, 1) for c in (64, 128, 256, 512)])
        self.fuse = nn.Sequential(nn.Conv2d(4 * 96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Conv2d(96, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
                                  nn.Conv2d(48, 1, 1))

    # Fuse pyramid features into a line probability map.
    def forward(self, x):
        import torch.nn.functional as F
        feats, y = [], self.stem(x)
        for layer in self.layers:
            y = layer(y)
            feats.append(y)
        p = [lat(f) for lat, f in zip(self.lateral, feats)]
        # Top-down feature pyramid fusion.
        for i in range(3, 0, -1):
            p[i - 1] = p[i - 1] + F.interpolate(p[i], size=p[i - 1].shape[-2:], mode="nearest")
        size = p[0].shape[-2:]
        y = self.fuse(torch.cat([p[0]] + [F.interpolate(q, size=size, mode="bilinear", align_corners=False) for q in p[1:]], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        return self.head(y)


# Detect text-line boxes from a page image.
@torch.no_grad()
def detect_lines(net, img, device, long_side=1536, threshold=0.6, shrink=0.5, grow=0.75):
    """Text-line boxes (x0, y0, x1, y1) in reading order."""
    import cv2
    a = np.asarray(img.convert("RGB"))
    s = min(1.0, long_side / max(a.shape[:2]))
    # Downscale large images before inference.
    if s < 1:
        a = cv2.resize(a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    H, W = a.shape[:2]
    a = cv2.copyMakeBorder(a, 0, (-H) % 32, 0, (-W) % 32, cv2.BORDER_REPLICATE)
    x = torch.from_numpy(((a.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1).copy())[None].to(device)
    prob = torch.sigmoid(net(x))[0, 0].float().cpu().numpy()[:(H + 1) // 2, :(W + 1) // 2]
    s /= 2
    n, labels, stats, _ = cv2.connectedComponentsWithStats((prob > threshold).astype(np.uint8), connectivity=8)
    boxes = []
    # Convert each connected component into a rotated bounding box.
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 6:
            continue
        x0, y0, w0, h0 = stats[k, :4]
        ys, xs = np.nonzero(labels[y0:y0 + h0, x0:x0 + w0] == k)
        (cx, cy), (w, h), angle = cv2.minAreaRect(np.stack([xs + x0, ys + y0], 1).astype(np.float32))
        if w < h:
            w, h, angle = h, w, angle + 90
        h_full = (h + 1) / shrink * grow
        corners = cv2.boxPoints(((cx, cy), (w + 1 + 0.2 * h_full, h_full), angle)) / s
        bx0, by0 = np.maximum(corners.min(0), 0)
        bx1, by1 = corners.max(0)
        bx1, by1 = min(float(img.width), bx1), min(float(img.height), by1)
        if by1 - by0 >= 6 and bx1 - bx0 >= 6:
            boxes.append((float(bx0), float(by0), float(bx1), float(by1)))
    return reading_order(boxes)


# ---------------------------------------------------------------- end-to-end

# End-to-end recognizer with optional line detection and LM.
class KhmerOCR:
    # Load recognition model, config and optional LM.
    def __init__(self, folder=".", use_lm=True, device=None):
        self.folder = folder
        from safetensors.torch import load_file
        cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
        self.charset, self.height, self.max_width = cfg["charset"], cfg["height"], cfg["max_width"]
        self.alpha, self.beta = cfg["lm_alpha"], cfg["lm_beta"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = CRNN(len(self.charset) + 1).to(self.device)
        self.model.load_state_dict(load_file(os.path.join(folder, "model.safetensors"), device=str(self.device)))
        self.model.eval()
        lm_path = os.path.join(folder, "char_lm.json.gz")
        self.lm = CharLM(lm_path) if use_lm and os.path.exists(lm_path) else None

    # Compute per-timestep CTC log-probabilities for one image.
    @torch.no_grad()
    def logprobs(self, image):
        im = (Image.open(image) if isinstance(image, (str, os.PathLike)) else image).convert("L")
        w, h = im.size
        im = im.resize((min(self.max_width, max(16, round(w * self.height / h))), self.height), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)[None, None].to(self.device)
        return self.model(x)[:, 0].float().cpu().numpy()

    # Read one cropped line with greedy or beam decoding.
    def read(self, image, use_lm=False):
        lp = self.logprobs(image)
        if use_lm and self.lm is not None:
            return beam_search(lp, self.charset, self.lm, self.alpha, self.beta)
        return greedy(lp, self.charset)

    # Detect lines on a page and read each crop.
    def read_page(self, image, use_lm=False, photo=False, min_score=0.3, min_height=6):
        """Full page -> [{"box": (x0, y0, x1, y1), "text": ...}] in reading order.

        photo=False: our Khmer text-line detector (handwritten and printed pages, documents).
        photo=True: pre-trained FAST word detector from docTR (pip install python-doctr), words grouped into lines.
        """
        img = image if isinstance(image, Image.Image) else Image.open(image)
        img = ImageOps.exif_transpose(img).convert("RGB")
        W, H = img.size
        # Choose line or word detector based on input type.
        if not photo:
            # Lazily load the line detector on first use.
            if not hasattr(self, "line_net"):
                from safetensors.torch import load_file
                self.line_net = LineNet().to(self.device).eval()
                self.line_net.load_state_dict(load_file(os.path.join(self.folder, "line_detector.safetensors"), device=str(self.device)))
            lines = detect_lines(self.line_net, img, self.device)
        else:
            # Lazily load the docTR word detector and group words into lines.
            if not hasattr(self, "detector"):
                from doctr.models import detection_predictor
                self.detector = detection_predictor("fast_base", pretrained=True).to(self.device)
            with torch.no_grad():
                words = self.detector([np.asarray(img)])[0]["words"]
            boxes = [(x0 * W, y0 * H, x1 * W, y1 * H) for x0, y0, x1, y1, s in words if s >= min_score]
            lines = group_lines([b for b in boxes if b[3] - b[1] >= min_height and b[2] - b[0] >= min_height / 2])
        out = []
        # Crop each padded line box and recognize its text.
        for x0, y0, x1, y1 in lines:
            h = y1 - y0
            crop = img.crop((max(0, int(x0 - 0.1 * h)), max(0, int(y0 - 0.15 * h)),
                             min(W, int(x1 + 0.1 * h)), min(H, int(y1 + 0.15 * h))))
            out.append({"box": (round(x0), round(y0), round(x1), round(y1)), "text": self.read(crop, use_lm)})
        return out
