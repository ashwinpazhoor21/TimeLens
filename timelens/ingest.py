"""Background ingest: frames and heartbeats from the extension -> OCR + embedding -> segments.

The extension already skips unchanged frames (stage A: tiny-thumbnail pixel diff) and sends a JSON heartbeat
instead. Here (stage B) an uploaded frame either extends a matching segment (same content: embedding cosine and
OCR-token Jaccard above thresholds) or starts a new one. Everything for one video is processed in arrival order.
"""
from __future__ import annotations

import io
import logging
import queue
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .config import Settings
from .models import OCR, Embedder
from .store import Store

log = logging.getLogger("timelens.ingest")
TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def ocr_tokens(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_RE.findall(text)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass
class FrameMeta:
    video_key: str
    site: str
    url: str
    title: str
    t: float
    duration: float | None = None
    playback_rate: float | None = None
    captured_at: float = field(default_factory=time.time)
    reason: str = "tick"

    @classmethod
    def from_dict(cls, d: dict) -> "FrameMeta":
        t = float(d["t"])
        if not np.isfinite(t) or t < 0:
            raise ValueError("t must be a finite, non-negative player timestamp")
        dur = d.get("duration")
        dur = float(dur) if dur is not None and np.isfinite(float(dur)) else None
        return cls(video_key=str(d["video_key"])[:512], site=str(d.get("site", ""))[:64],
                   url=str(d["url"])[:2048], title=str(d.get("title", ""))[:500], t=t, duration=dur,
                   playback_rate=d.get("playback_rate"), captured_at=float(d.get("captured_at") or time.time()),
                   reason=str(d.get("reason", "tick"))[:32])


@dataclass
class OpenSegment:
    seg_id: int
    video_id: int
    t_start: float
    t_end: float


class Ingestor:
    def __init__(self, settings: Settings, store: Store, embedder: Embedder, ocr: OCR, batch_size: int = 8):
        self.s, self.store, self.embedder, self.ocr = settings, store, embedder, ocr
        self.batch_size = batch_size
        self.q: queue.Queue = queue.Queue(maxsize=256)
        self.open: dict[str, OpenSegment] = {}
        self.need_frame: set[str] = set()
        self.stats = {"frames": 0, "heartbeats": 0, "segments_created": 0, "segments_extended": 0,
                      "heartbeats_unmatched": 0, "errors": 0, "ocr_ms": 0.0, "embed_ms": 0.0}
        self._thread = threading.Thread(target=self._run, name="timelens-ingest", daemon=True)
        self._idle = threading.Event()
        self._idle.set()

    def start(self) -> None:
        self._thread.start()

    def submit_frame(self, meta: FrameMeta, jpeg: bytes) -> None:
        self._idle.clear()
        self.q.put_nowait(("frame", meta, jpeg))

    def submit_heartbeat(self, meta: FrameMeta) -> None:
        self._idle.clear()
        self.q.put_nowait(("heartbeat", meta, None))

    def wants_frame(self, video_key: str) -> bool:
        return video_key in self.need_frame

    def drain(self, timeout: float = 30.0) -> bool:
        """Block until the queue is empty and the worker is idle (tests and benchmarks)."""
        end = time.time() + timeout
        while time.time() < end:
            if self.q.empty() and self._idle.wait(0.05):
                return True
        return False

    # ---- worker -------------------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            items = [self.q.get()]
            self._idle.clear()
            while len(items) < self.batch_size:
                try:
                    items.append(self.q.get_nowait())
                except queue.Empty:
                    break
            try:
                self._process(items)
            except Exception:  # keep the worker alive; count and log
                log.exception("ingest batch failed")
                self.stats["errors"] += 1
            if self.q.empty():
                self._idle.set()

    def _process(self, items: list) -> None:
        frames = [(m, jpeg) for kind, m, jpeg in items if kind == "frame"]
        decoded = {id(m): Image.open(io.BytesIO(jpeg)).convert("RGB") for m, jpeg in frames}
        vecs: dict[int, np.ndarray] = {}
        if frames:
            t0 = time.perf_counter()
            out = self.embedder.embed_images([decoded[id(m)] for m, _ in frames])
            self.stats["embed_ms"] += (time.perf_counter() - t0) * 1000
            vecs = {id(m): v for (m, _), v in zip(frames, out)}
        for kind, meta, jpeg in items:
            if kind == "frame":
                self._frame(meta, jpeg, decoded[id(meta)], vecs[id(meta)])
            else:
                self._heartbeat(meta)

    def _thumb(self, img: Image.Image) -> bytes:
        w = min(self.s.thumb_width, img.width)
        th = img.resize((w, max(1, round(img.height * w / img.width))), Image.LANCZOS)
        buf = io.BytesIO()
        th.save(buf, "WEBP", quality=72)
        return buf.getvalue()

    def _frame(self, m: FrameMeta, jpeg: bytes, img: Image.Image, vec: np.ndarray) -> None:
        self.stats["frames"] += 1
        vid = self.store.upsert_video(m.video_key, m.site, m.url, m.title, m.duration)
        t0 = time.perf_counter()
        lines = self.ocr.read(jpeg)
        self.stats["ocr_ms"] += (time.perf_counter() - t0) * 1000
        text = "\n".join(lines)
        toks = ocr_tokens(text)

        cand = []
        op = self.open.get(m.video_key)
        if op and op.video_id == vid and op.t_start - 1.0 <= m.t <= op.t_end + self.s.seg_max_gap:
            cand = self.store.segments_by_ids([op.seg_id]).values()
        if not cand:  # re-watching an earlier part, or open-segment state lost
            cand = self.store.segments_near(vid, m.t, self.s.seg_max_gap)
        for c in cand:
            cvec = self.store.matrix.get(c["id"])
            if cvec is None:
                continue
            ctoks = ocr_tokens(c["ocr_text"])
            if float(cvec @ vec) >= self.s.seg_cosine and jaccard(toks, ctoks) >= self.s.seg_jaccard:
                self.store.extend_segment(c["id"], m.t, m.captured_at)
                if len(toks) > len(ctoks):  # fuller version of the same content (e.g. slide build)
                    self.store.replace_representative(c["id"], vid, m.t, text, len(toks), vec, self._thumb(img))
                self.open[m.video_key] = OpenSegment(c["id"], vid, min(c["t_start"], m.t), max(c["t_end"], m.t))
                self.stats["segments_extended"] += 1
                self.need_frame.discard(m.video_key)
                return
        sid = self.store.add_segment(vid, m.t, m.captured_at, text, len(toks), vec, self._thumb(img))
        self.open[m.video_key] = OpenSegment(sid, vid, m.t, m.t)
        self.stats["segments_created"] += 1
        self.need_frame.discard(m.video_key)

    def _heartbeat(self, m: FrameMeta) -> None:
        """Pixels unchanged since the last uploaded frame: extend the segment that frame landed in."""
        self.stats["heartbeats"] += 1
        op = self.open.get(m.video_key)
        if op and op.t_start - 1.0 <= m.t <= op.t_end + self.s.seg_max_gap:
            self.store.extend_segment(op.seg_id, m.t, m.captured_at)
            op.t_start, op.t_end = min(op.t_start, m.t), max(op.t_end, m.t)
            return
        self.stats["heartbeats_unmatched"] += 1
        self.need_frame.add(m.video_key)  # ask the extension to upload a real frame next time
