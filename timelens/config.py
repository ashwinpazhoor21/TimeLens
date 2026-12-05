"""Runtime settings. Everything is local; override with TIMELENS_* environment variables.

Thresholds marked "tune" are starting points from research/00-design.md, not validated values.
"""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

# Extension id is pinned by the public key in extension/manifest.json ("key").
DEFAULT_EXTENSION_ID = "oabjbjochghgblgjekcjeloboefjkhih"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"TIMELENS_{name}", default)


@dataclass
class Settings:
    home: Path = field(default_factory=lambda: Path(_env("HOME", str(Path.home() / ".timelens"))))
    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_env("PORT", "8765")))
    model: str = field(default_factory=lambda: _env("MODEL", "MobileCLIP2-S2"))
    pretrained: str = field(default_factory=lambda: _env("PRETRAINED", "dfndr2b"))
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))  # auto | mps | cuda | cpu
    ocr: str = field(default_factory=lambda: _env("OCR", "auto"))  # auto | vision | none
    extension_ids: list[str] = field(
        default_factory=lambda: _env("EXTENSION_IDS", DEFAULT_EXTENSION_ID).split(","))

    thumb_width: int = 480
    max_upload_bytes: int = 4 * 1024 * 1024
    # Segment building (server-side stage B). tune
    seg_cosine: float = 0.93       # same content if cosine to the segment anchor >= this ...
    seg_jaccard: float = 0.8       # ... and OCR token Jaccard >= this
    seg_max_gap: float = 12.0      # a sample more than this many seconds after t_end starts a new segment
    # Search. tune
    rrf_k: int = 60
    candidates: int = 200
    group_gap: float = 10.0
    group_floor: float = 0.6
    group_max_span: float = 180.0
    per_video_cap: int = 3
    preroll: float = 3.0
    low_conf_z: float = 3.0

    @property
    def db_path(self) -> Path:
        return self.home / "index.sqlite3"

    @property
    def thumbs_dir(self) -> Path:
        return self.home / "thumbs"

    @property
    def token_path(self) -> Path:
        return self.home / "token"

    @property
    def allowed_origins(self) -> list[str]:
        return [f"chrome-extension://{i.strip()}" for i in self.extension_ids if i.strip()]

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        os.chmod(self.home, 0o700)
        self.thumbs_dir.mkdir(exist_ok=True)

    def token(self) -> str:
        """Shared secret the extension must send as a bearer token. Created on first run (mode 0600)."""
        if env := os.environ.get("TIMELENS_TOKEN"):
            return env
        if not self.token_path.exists():
            self.ensure_dirs()
            self.token_path.write_text(secrets.token_urlsafe(24))
            os.chmod(self.token_path, 0o600)
        return self.token_path.read_text().strip()
