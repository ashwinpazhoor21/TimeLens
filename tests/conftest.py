"""Synthetic fixtures only. Nothing here is used for retrieval-quality measurements."""
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from timelens.config import Settings
from timelens.ingest import FrameMeta, Ingestor
from timelens.models import FakeEmbedder, FakeOCR
from timelens.search import Searcher
from timelens.store import Store


def slide(color, text="", noise=0.0, seed=0, size=(640, 360)) -> bytes:
    """A flat-colour 'slide' JPEG; FakeOCR reads `text` back from the JPEG comment."""
    img = Image.new("RGB", size, color)
    ImageDraw.Draw(img).rectangle([40, 40, 200, 120], fill=(255 - color[0], 255 - color[1], 255 - color[2]))
    if noise:
        arr = np.asarray(img, np.float32)
        arr += np.random.default_rng(seed).normal(0, noise, arr.shape)
        img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90, comment=text.encode())
    return buf.getvalue()


def meta(t, key="yt:abc", title="Lecture 1", **kw) -> FrameMeta:
    return FrameMeta.from_dict({"video_key": key, "site": "youtube", "url": f"https://www.youtube.com/watch?v={key[3:]}",
                                "title": title, "t": t, "duration": 3600, **kw})


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("TIMELENS_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TIMELENS_TOKEN", raising=False)
    s = Settings()
    s.ensure_dirs()
    return s


@pytest.fixture
def stack(settings):
    emb, ocr = FakeEmbedder(), FakeOCR()
    store = Store(settings.db_path, settings.thumbs_dir, emb.name, emb.dim)
    ing = Ingestor(settings, store, emb, ocr)
    ing.start()
    return settings, store, ing, Searcher(settings, store, emb)
