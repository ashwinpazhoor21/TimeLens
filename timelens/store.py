"""On-disk index (SQLite) + in-RAM vector matrix.

One row per *segment*: a stretch of player time during which the same content (e.g. one slide) was on screen.
Only a small thumbnail per segment is written to disk; captured frames are discarded after embedding and OCR.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;
PRAGMA secure_delete=ON;
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY,
    video_key TEXT UNIQUE NOT NULL,      -- yt:<id> or url:<canonical page url>
    site TEXT NOT NULL,
    url TEXT NOT NULL,                   -- URL used to reopen the video
    title TEXT NOT NULL,
    duration REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    t_start REAL NOT NULL,               -- player time of the first sample showing this content
    t_end REAL NOT NULL,                 -- player time of the last sample still showing it
    t_rep REAL NOT NULL,                 -- player time of the representative frame (thumbnail/embedding)
    n_samples INTEGER NOT NULL DEFAULT 1,
    first_seen_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    ocr_text TEXT NOT NULL DEFAULT '',
    ocr_ntok INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS segments_video_t ON segments(video_id, t_start);
CREATE TABLE IF NOT EXISTS embeddings (
    segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    vec BLOB NOT NULL,                   -- float16, L2-normalised
    PRIMARY KEY (segment_id, model)
) WITHOUT ROWID;
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    ocr_text, content='segments', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts(rowid, ocr_text) VALUES (new.id, new.ocr_text); END;
CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, ocr_text) VALUES ('delete', old.id, old.ocr_text); END;
CREATE TRIGGER IF NOT EXISTS segments_au AFTER UPDATE OF ocr_text ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, ocr_text) VALUES ('delete', old.id, old.ocr_text);
    INSERT INTO segments_fts(rowid, ocr_text) VALUES (new.id, new.ocr_text); END;
"""


class VectorMatrix:
    """Append-only float32 matrix with masked deletes. Brute-force search is ~5 ms at 10^5 x 512 on an M2 Max."""

    def __init__(self, dim: int):
        self.dim = dim
        self._x = np.zeros((256, dim), np.float32)
        self._ids = np.full(256, -1, np.int64)
        self._vid = np.full(256, -1, np.int64)
        self.n = 0
        self.row_of: dict[int, int] = {}

    def upsert(self, seg_id: int, video_id: int, vec: np.ndarray) -> None:
        if seg_id in self.row_of:
            self._x[self.row_of[seg_id]] = vec
            return
        if self.n == len(self._x):
            grow = len(self._x)
            self._x = np.concatenate([self._x, np.zeros((grow, self.dim), np.float32)])
            self._ids = np.concatenate([self._ids, np.full(grow, -1, np.int64)])
            self._vid = np.concatenate([self._vid, np.full(grow, -1, np.int64)])
        self._x[self.n], self._ids[self.n], self._vid[self.n] = vec, seg_id, video_id
        self.row_of[seg_id] = self.n
        self.n += 1

    def remove_video(self, video_id: int) -> None:
        rows = np.nonzero(self._vid[: self.n] == video_id)[0]
        for r in rows:
            self.row_of.pop(int(self._ids[r]), None)
            self._ids[r] = -1
            self._x[r] = 0.0
        self._vid[rows] = -1

    def get(self, seg_id: int) -> np.ndarray | None:
        r = self.row_of.get(seg_id)
        return None if r is None else self._x[r]

    def scores(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(segment_ids, cosine scores) for all live rows."""
        live = self._ids[: self.n] >= 0
        return self._ids[: self.n][live], (self._x[: self.n] @ q)[live]


class Store:
    def __init__(self, db_path: Path, thumbs_dir: Path, model: str, dim: int):
        self.thumbs_dir = thumbs_dir
        self.model = model
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.matrix = VectorMatrix(dim)
        for r in self.conn.execute(
                "SELECT e.segment_id, s.video_id, e.vec FROM embeddings e JOIN segments s ON s.id=e.segment_id"
                " WHERE e.model=? ORDER BY e.segment_id", (model,)):
            self.matrix.upsert(r[0], r[1], np.frombuffer(r[2], np.float16).astype(np.float32))

    # ---- videos ---------------------------------------------------------------------------------
    def upsert_video(self, video_key: str, site: str, url: str, title: str, duration: float | None) -> int:
        now = time.time()
        with self._lock, self.conn:
            row = self.conn.execute("SELECT id FROM videos WHERE video_key=?", (video_key,)).fetchone()
            if row:
                self.conn.execute(
                    "UPDATE videos SET title=COALESCE(NULLIF(?, ''), title), url=?, duration=COALESCE(?, duration),"
                    " updated_at=? WHERE id=?", (title, url, duration, now, row["id"]))
                return row["id"]
            return self.conn.execute(
                "INSERT INTO videos(video_key, site, url, title, duration, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?)", (video_key, site, url, title or url, duration, now, now)).lastrowid

    def video_id_for_key(self, video_key: str) -> int | None:
        r = self.conn.execute("SELECT id FROM videos WHERE video_key=?", (video_key,)).fetchone()
        return r[0] if r else None

    def get_video(self, video_id: int) -> dict | None:
        r = self.conn.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
        return dict(r) if r else None

    def list_videos(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT v.*, COUNT(s.id) AS segments, COALESCE(SUM(s.n_samples), 0) AS samples,"
            " (SELECT s2.id FROM segments s2 WHERE s2.video_id=v.id ORDER BY s2.t_start LIMIT 1) AS thumb_segment"
            " FROM videos v LEFT JOIN segments s ON s.video_id=v.id GROUP BY v.id ORDER BY v.updated_at DESC")
        return [{**dict(r), "coverage": self.coverage(r["id"])} for r in rows.fetchall()]

    def coverage(self, video_id: int, gap: float = 15.0) -> list[list[float]]:
        """Merged [start, end] ranges of player time that were indexed."""
        out: list[list[float]] = []
        for a, b in self.conn.execute(
                "SELECT t_start, t_end FROM segments WHERE video_id=? ORDER BY t_start", (video_id,)):
            if out and a - out[-1][1] <= gap:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    def delete_video(self, video_id: int) -> bool:
        with self._lock:
            with self.conn:
                deleted = self.conn.execute("DELETE FROM videos WHERE id=?", (video_id,)).rowcount > 0
            self.matrix.remove_video(video_id)
        vdir = self.thumbs_dir / str(video_id)
        if vdir.exists():
            for p in vdir.iterdir():
                p.unlink()
            vdir.rmdir()
        return deleted

    # ---- segments -------------------------------------------------------------------------------
    def segments_near(self, video_id: int, t: float, gap: float) -> list[sqlite3.Row]:
        """Segments of this video whose [t_start - gap, t_end + gap] contains t, nearest first."""
        return self.conn.execute(
            "SELECT * FROM segments WHERE video_id=? AND t_start-?<=? AND t_end+?>=?"
            " ORDER BY MIN(ABS(t_start-?), ABS(t_end-?))", (video_id, gap, t, gap, t, t, t)).fetchall()

    def add_segment(self, video_id: int, t: float, seen_at: float, ocr_text: str, ocr_ntok: int,
                    vec: np.ndarray, thumb: bytes) -> int:
        with self._lock:
            with self.conn:
                sid = self.conn.execute(
                    "INSERT INTO segments(video_id, t_start, t_end, t_rep, first_seen_at, last_seen_at, ocr_text,"
                    " ocr_ntok) VALUES (?,?,?,?,?,?,?,?)",
                    (video_id, t, t, t, seen_at, seen_at, ocr_text, ocr_ntok)).lastrowid
                self.conn.execute("INSERT INTO embeddings(segment_id, model, vec) VALUES (?,?,?)",
                                  (sid, self.model, vec.astype(np.float16).tobytes()))
                self.conn.execute("UPDATE videos SET updated_at=? WHERE id=?", (seen_at, video_id))
            self.matrix.upsert(sid, video_id, vec)
        self._write_thumb(video_id, sid, thumb)
        return sid

    def extend_segment(self, seg_id: int, t: float, seen_at: float) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE segments SET t_start=MIN(t_start, ?), t_end=MAX(t_end, ?), n_samples=n_samples+1,"
                " last_seen_at=? WHERE id=?", (t, t, seen_at, seg_id))

    def replace_representative(self, seg_id: int, video_id: int, t: float, ocr_text: str, ocr_ntok: int,
                               vec: np.ndarray, thumb: bytes) -> None:
        """Use a fuller frame (e.g. a slide after all bullets appeared) as the segment's searchable content."""
        with self._lock:
            with self.conn:
                self.conn.execute("UPDATE segments SET t_rep=?, ocr_text=?, ocr_ntok=? WHERE id=?",
                                  (t, ocr_text, ocr_ntok, seg_id))
                self.conn.execute("UPDATE embeddings SET vec=? WHERE segment_id=? AND model=?",
                                  (vec.astype(np.float16).tobytes(), seg_id, self.model))
            self.matrix.upsert(seg_id, video_id, vec)
        self._write_thumb(video_id, seg_id, thumb)

    def _write_thumb(self, video_id: int, seg_id: int, thumb: bytes) -> None:
        vdir = self.thumbs_dir / str(video_id)
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / f"{seg_id}.webp").write_bytes(thumb)

    def thumb_path(self, seg_id: int) -> Path | None:
        r = self.conn.execute("SELECT video_id FROM segments WHERE id=?", (seg_id,)).fetchone()
        p = self.thumbs_dir / str(r[0]) / f"{seg_id}.webp" if r else None
        return p if p and p.exists() else None

    def segments_by_ids(self, ids: list[int]) -> dict[int, sqlite3.Row]:
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        return {r["id"]: r for r in self.conn.execute(f"SELECT * FROM segments WHERE id IN ({q})", ids)}

    def text_search(self, match: str, limit: int) -> list[tuple[int, float, str]]:
        """(segment_id, bm25 (lower is better), snippet with [matched] terms)."""
        if not match:
            return []
        try:
            rows = self.conn.execute(
                "SELECT rowid, bm25(segments_fts) AS s, snippet(segments_fts, 0, '[', ']', '…', 10)"
                " FROM segments_fts WHERE segments_fts MATCH ? ORDER BY s LIMIT ?", (match, limit)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(r[0], r[1], r[2]) for r in rows]

    def stats(self) -> dict:
        one = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        return {"videos": one("SELECT COUNT(*) FROM videos"), "segments": one("SELECT COUNT(*) FROM segments"),
                "samples": one("SELECT COALESCE(SUM(n_samples),0) FROM segments"),
                "vectors_in_memory": int((self.matrix._ids[: self.matrix.n] >= 0).sum())}
