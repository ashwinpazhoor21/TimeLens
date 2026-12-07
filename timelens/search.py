"""Hybrid search: visual (image-text cosine over segment embeddings) + OCR keywords (FTS5 bm25).

Fusion is weighted reciprocal-rank fusion with a small query-type gate; adjacent matching segments of the same
video are grouped into one result. See research/03-index-and-retrieval.md for the reasoning and open questions.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .models import Embedder
from .store import Store

# Words that describe *where/how* rather than *what*; dropped from the keyword side only.
META_WORDS = {
    "slide", "slides", "screen", "frame", "video", "lecture", "moment", "part", "point", "where", "when", "show",
    "shows", "showing", "shown", "with", "the", "a", "an", "of", "on", "in", "at", "to", "for", "and", "or", "is",
    "are", "was", "were", "that", "this", "it", "he", "she", "they", "about", "find", "from", "which", "what",
    "some", "there", "talks", "talked", "explains", "explained", "discusses", "mentioned", "wrote",
}
# Words that signal a picture-like query: the keyword side is down-weighted unless the OCR vocabulary covers it.
VISUAL_WORDS = {
    "diagram", "chart", "graph", "plot", "picture", "image", "photo", "drawing", "drawn", "figure", "illustration",
    "tree", "map", "table", "whiteboard", "blackboard", "board", "face", "person", "man", "woman", "people",
    "animation", "screenshot", "logo", "arrow", "arrows", "flowchart", "histogram", "bar", "pie", "curve", "color",
    "colour", "red", "blue", "green", "handwritten", "sketch", "code", "terminal", "equation",
}
WORD_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass
class ParsedQuery:
    raw: str
    phrases: list[str]
    terms: list[str]
    visual_words: list[str]


def parse_query(q: str) -> ParsedQuery:
    phrases = [p.strip() for p in re.findall(r'"([^"]+)"', q) if p.strip()]
    rest = re.sub(r'"[^"]*"', " ", q)
    words = [w.lower() for w in WORD_RE.findall(rest)]
    terms = list(dict.fromkeys(w for w in words if w not in META_WORDS and len(w) > 1))
    return ParsedQuery(q.strip(), phrases, terms, [w for w in words if w in VISUAL_WORDS])


def fts_match(pq: ParsedQuery) -> str:
    """Build an FTS5 MATCH string with every token quoted, so input like `T(n)` can't be a syntax error."""
    parts = []
    for p in pq.phrases:
        toks = WORD_RE.findall(p)
        if toks:
            parts.append('"' + " ".join(toks) + '"')
    parts += [f'"{t}"' for t in pq.terms]
    return " OR ".join(parts)


def gate(pq: ParsedQuery, text_hits: int) -> tuple[float, float]:
    """(visual weight, text weight). Starting values from research; tune on the labelled dev split."""
    if text_hits == 0:
        return 1.0, 0.0
    if pq.phrases:
        return 0.6, 1.0
    if pq.visual_words and len(pq.visual_words) >= len(pq.terms) / 2:
        return 1.0, 0.3
    return 1.0, 1.0


class Searcher:
    def __init__(self, settings: Settings, store: Store, embedder: Embedder):
        self.s, self.store, self.embedder = settings, store, embedder

    def search(self, q: str, limit: int = 10) -> dict:
        t0 = time.perf_counter()
        pq = parse_query(q)
        s = self.s

        # visual side: cosine over every segment vector (brute force), z-scored against the corpus
        qv = self.embedder.embed_text(pq.raw)
        t_embed = time.perf_counter()
        ids, cos = self.store.matrix.scores(qv)
        vis_rank: dict[int, int] = {}
        vis_z: dict[int, float] = {}
        if len(ids):
            mu, sd = float(cos.mean()), float(cos.std()) or 1.0
            k = min(s.candidates, len(ids))
            top = np.argpartition(-cos, k - 1)[:k]
            top = top[np.argsort(-cos[top])]
            for r, i in enumerate(top, 1):
                sid = int(ids[i])
                vis_rank[sid] = r
                vis_z[sid] = (float(cos[i]) - mu) / sd

        # keyword side: FTS5 bm25 over OCR text
        txt = self.store.text_search(fts_match(pq), s.candidates)
        txt_rank = {sid: r for r, (sid, _, _) in enumerate(txt, 1)}
        snippets = {sid: snip for sid, _, snip in txt}

        w_vis, w_txt = gate(pq, len(txt))
        fused: dict[int, float] = {}
        for sid, r in vis_rank.items():
            fused[sid] = fused.get(sid, 0.0) + w_vis / (s.rrf_k + r)
        for sid, r in txt_rank.items():
            fused[sid] = fused.get(sid, 0.0) + w_txt / (s.rrf_k + r)

        results = self._group(fused, vis_z, vis_rank, txt_rank, snippets, limit)
        best_z = max(vis_z.values(), default=0.0)
        return {
            "query": q, "terms": pq.terms, "phrases": pq.phrases, "weights": {"visual": w_vis, "text": w_txt},
            "low_confidence": not txt and best_z < s.low_conf_z,
            "timing_ms": {"embed": round((t_embed - t0) * 1000, 2),
                          "total": round((time.perf_counter() - t0) * 1000, 2)},
            "results": results,
        }

    def _group(self, fused, vis_z, vis_rank, txt_rank, snippets, limit) -> list[dict]:
        s = self.s
        order = sorted(fused, key=fused.get, reverse=True)[: s.candidates]
        segs = self.store.segments_by_ids(order)
        used: set[int] = set()
        per_video: dict[int, int] = {}
        out: list[dict] = []
        for sid in order:
            if sid in used or sid not in segs or len(out) >= limit:
                continue
            seg = segs[sid]
            vid = seg["video_id"]
            if per_video.get(vid, 0) >= s.per_video_cap:
                continue
            peak = fused[sid]
            # absorb neighbouring segments of the same video that also score well
            members = [seg]
            lo, hi = seg["t_start"], seg["t_end"]
            for oid in order:
                if oid in used or oid == sid or oid not in segs:
                    continue
                o = segs[oid]
                if o["video_id"] != vid or fused[oid] < s.group_floor * peak:
                    continue
                if o["t_start"] - hi <= s.group_gap and lo - o["t_end"] <= s.group_gap and \
                        max(hi, o["t_end"]) - min(lo, o["t_start"]) <= s.group_max_span:
                    members.append(o)
                    lo, hi = min(lo, o["t_start"]), max(hi, o["t_end"])
                    used.add(oid)
            used.add(sid)
            per_video[vid] = per_video.get(vid, 0) + 1
            video = self.store.get_video(vid)
            why = []
            if sid in txt_rank:
                why.append("text")
            if sid in vis_rank and vis_rank[sid] <= 20:
                why.append("visual")
            out.append({
                "segment_id": sid, "video_id": vid, "video_key": video["video_key"], "site": video["site"],
                "title": video["title"], "url": video["url"],
                "t": seg["t_start"], "t_end": seg["t_end"], "t_rep": seg["t_rep"],
                "span": [lo, hi], "seek_to": max(0.0, seg["t_start"] - s.preroll),
                "score": round(peak, 5), "visual_z": round(vis_z.get(sid, 0.0), 2),
                "visual_rank": vis_rank.get(sid), "text_rank": txt_rank.get(sid),
                "snippet": snippets.get(sid, ""), "matched": why, "segments": len(members),
            })
        return out
