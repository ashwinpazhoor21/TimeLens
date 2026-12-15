"""Smoke test with the real model + Apple Vision OCR on rendered (synthetic) slides.

Run: pytest -m model. This checks wiring, not retrieval quality; quality numbers come from the labelled eval.
"""
import io

import pytest
from conftest import meta
from PIL import Image, ImageDraw, ImageFont

pytestmark = pytest.mark.model


def _font(size):
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)


def tree_slide():
    img = Image.new("RGB", (1280, 720), "white")
    d = ImageDraw.Draw(img)
    d.text((80, 40), "Binary Search Trees: insert(k)", fill="black", font=_font(48))
    nodes = {(640, 220): "8", (400, 380): "3", (880, 380): "10", (300, 540): "1", (500, 540): "6", (980, 540): "14"}
    for a, b in [((640, 220), (400, 380)), ((640, 220), (880, 380)), ((400, 380), (300, 540)),
                 ((400, 380), (500, 540)), ((880, 380), (980, 540))]:
        d.line([a, b], fill="black", width=4)
    for (x, y), t in nodes.items():
        d.ellipse([x - 40, y - 40, x + 40, y + 40], outline="black", width=4, fill="#cde")
        d.text((x - 14, y - 26), t, fill="black", font=_font(44))
    return img


def bar_slide():
    img = Image.new("RGB", (1280, 720), "white")
    d = ImageDraw.Draw(img)
    d.text((80, 40), "Quarterly results", fill="black", font=_font(48))
    for i, h in enumerate([200, 350, 280, 450]):
        d.rectangle([200 + i * 220, 650 - h, 340 + i * 220, 650], fill=["#e55", "#5a5", "#55e", "#ea5"][i])
    return img


def code_slide():
    img = Image.new("RGB", (1280, 720), (30, 30, 30))
    d = ImageDraw.Draw(img)
    code = ["def merge_sort(xs):", "    if len(xs) <= 1:", "        return xs", "    mid = len(xs) // 2",
            "    left = merge_sort(xs[:mid])", "    right = merge_sort(xs[mid:])", "    return merge(left, right)"]
    for i, line in enumerate(code):
        d.text((80, 80 + i * 70), line, fill=(220, 220, 220), font=_font(44))
    return img


def jpeg(img):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=85)
    return b.getvalue()


def test_real_model_finds_slides(settings):
    from timelens.ingest import Ingestor
    from timelens.models import OpenClipEmbedder, VisionOCR
    from timelens.search import Searcher
    from timelens.store import Store

    emb = OpenClipEmbedder(settings.model, settings.pretrained)
    store = Store(settings.db_path, settings.thumbs_dir, emb.name, emb.dim)
    ing = Ingestor(settings, store, emb, VisionOCR())
    ing.start()
    for t, img in [(30, bar_slide()), (95, tree_slide()), (160, code_slide())]:
        ing.submit_frame(meta(t), jpeg(img))
    assert ing.drain(120)
    texts = dict(store.conn.execute("SELECT t_start, ocr_text FROM segments"))
    assert "merge_sort" in texts[160]  # language correction off keeps code identifiers intact
    s = Searcher(settings, store, emb)
    assert s.search("the slide with the tree diagram")["results"][0]["t"] == 95
    assert s.search("a bar chart")["results"][0]["t"] == 30
    assert s.search("merge_sort recursion code")["results"][0]["t"] == 160
    print({k: v[:60] for k, v in texts.items()}, emb.device)
