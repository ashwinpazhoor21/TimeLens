"""Image-text embedding and OCR backends.

Real backends: open_clip (MobileCLIP2-S2 by default) on MPS/CUDA/CPU, Apple Vision OCR via pyobjc.
Fake backends exist so unit tests run without model weights; they are never used for reported measurements.
"""
from __future__ import annotations

import hashlib
import io
import logging
import re
import sys
import threading
from typing import Protocol

import numpy as np
from PIL import Image

log = logging.getLogger("timelens.models")


class Embedder(Protocol):
    name: str
    dim: int

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...
    def embed_text(self, text: str) -> np.ndarray: ...


class OCR(Protocol):
    name: str

    def read(self, jpeg: bytes) -> list[str]: ...


def pick_device(pref: str) -> str:
    import torch
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class OpenClipEmbedder:
    """Squash-resizes frames to the model's square input instead of center-cropping (keeps the full 16:9 frame)."""

    def __init__(self, model: str, pretrained: str, device: str = "auto"):
        import open_clip
        import torch
        self.torch = torch
        self.device = pick_device(device)
        m, _, _ = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        try:  # MobileOne/FastViT branches fuse into single convs for inference
            from timm.utils import reparameterize_model
            m = reparameterize_model(m)
        except Exception:  # pragma: no cover - non-timm towers
            pass
        self.dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.model = m.eval().to(self.device, self.dtype)
        self.tokenizer = open_clip.get_tokenizer(model)
        cfg = getattr(self.model.visual, "preprocess_cfg", {}) or {}
        size = cfg.get("size", 256)
        self.size = size if isinstance(size, int) else size[0]
        self.mean = torch.tensor(cfg.get("mean", (0.0, 0.0, 0.0)), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.get("std", (1.0, 1.0, 1.0)), device=self.device).view(1, 3, 1, 1)
        self.name = f"{model}/{pretrained}"
        self._lock = threading.Lock()
        self.dim = int(self.embed_text("warm up").shape[0])

    def _norm(self, x):
        x = x.float()
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy()

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        arr = np.stack([np.asarray(im.convert("RGB").resize((self.size, self.size), Image.BILINEAR,
                                                             reducing_gap=2.0)) for im in images])
        with self._lock, torch.inference_mode():
            x = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).float().div_(255)
            x = ((x - self.mean) / self.std).to(self.dtype)
            out = self.model.encode_image(x)
            if not torch.isfinite(out).all():  # fp16 overflow guard (seen on out-of-range inputs)
                out = self.model.float().encode_image(x.float())
                self.model.to(self.dtype)
        return self._norm(out)

    def embed_text(self, text: str) -> np.ndarray:
        torch = self.torch
        with self._lock, torch.inference_mode():
            out = self.model.encode_text(self.tokenizer([text]).to(self.device))
        return self._norm(out)[0]


class VisionOCR:
    """Apple Vision VNRecognizeTextRequest, accurate level, language correction off (keeps code tokens intact)."""

    name = "apple-vision-accurate"

    def __init__(self, languages: tuple[str, ...] = ("en-US",)):
        import objc  # noqa: F401
        import Vision
        from Foundation import NSData
        self.Vision, self.NSData, self.languages = Vision, NSData, list(languages)

    def read(self, jpeg: bytes) -> list[str]:
        import objc
        with objc.autorelease_pool():
            data = self.NSData.dataWithBytes_length_(jpeg, len(jpeg))
            handler = self.Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            req = self.Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(self.Vision.VNRequestTextRecognitionLevelAccurate)
            req.setUsesLanguageCorrection_(False)
            req.setRecognitionLanguages_(self.languages)
            ok, err = handler.performRequests_error_([req], None)
            if not ok:
                log.warning("Vision OCR failed: %s", err)
                return []
            return [str(r.topCandidates_(1)[0].string()) for r in (req.results() or [])]


class NoOCR:
    name = "none"

    def read(self, jpeg: bytes) -> list[str]:
        return []


def make_ocr(pref: str) -> OCR:
    if pref in ("auto", "vision") and sys.platform == "darwin":
        try:
            return VisionOCR()
        except Exception as e:  # pragma: no cover
            if pref == "vision":
                raise
            log.warning("Apple Vision OCR unavailable (%s); OCR disabled", e)
    return NoOCR()


# ---- fakes for unit tests ---------------------------------------------------------------------------
class FakeEmbedder:
    """Deterministic stand-in: image -> downsampled pixels; text -> hash. Only for tests."""

    name = "fake/v1"
    dim = 48

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        v = np.stack([np.asarray(im.convert("RGB").resize((4, 4)), np.float32).ravel() - 127.5 for im in images])
        v += 1e-3
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def embed_text(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(int(hashlib.sha1(text.encode()).hexdigest()[:8], 16))
        v = rng.standard_normal(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)


class FakeOCR:
    """Reads text that tests embed in the JPEG comment field. Only for tests."""

    name = "fake-ocr"

    def read(self, jpeg: bytes) -> list[str]:
        txt = Image.open(io.BytesIO(jpeg)).info.get("comment", b"")
        txt = txt.decode() if isinstance(txt, bytes) else txt
        return [line for line in re.split(r"\n", txt) if line]
