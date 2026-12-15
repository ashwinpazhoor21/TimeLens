"""Localhost service: receives frames from the extension, builds the index, answers searches.

Security (local-only service, but any web page can try to reach 127.0.0.1):
  * binds 127.0.0.1; Host header must be 127.0.0.1/localhost (blocks DNS rebinding)
  * every /api route except /api/ping needs `Authorization: Bearer <token>` (token file in TIMELENS_HOME, 0600)
  * if an Origin header is present it must be the pinned extension origin
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import urllib.parse
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .ingest import FrameMeta, Ingestor
from .models import FakeEmbedder, FakeOCR, OpenClipEmbedder, make_ocr
from .search import Searcher
from .store import Store

log = logging.getLogger("timelens")


class Service:
    """Holds the store/model/ingestor. The model loads in a background thread so /api/ping answers at once."""

    def __init__(self, settings: Settings, embedder=None, ocr=None):
        self.s = settings
        self.s.ensure_dirs()
        self.token = settings.token()
        self.ready = threading.Event()
        self.error: str | None = None
        self.embedder, self.ocr = embedder, ocr
        self.store = self.ingestor = self.searcher = None
        self.loaded_in_s: float | None = None

    def load(self) -> None:
        try:
            t0 = time.time()
            if self.embedder is None:
                self.embedder = OpenClipEmbedder(self.s.model, self.s.pretrained, self.s.device)
            if self.ocr is None:
                self.ocr = make_ocr(self.s.ocr)
            self.store = Store(self.s.db_path, self.s.thumbs_dir, self.embedder.name, self.embedder.dim)
            self.ingestor = Ingestor(self.s, self.store, self.embedder, self.ocr)
            self.ingestor.start()
            self.searcher = Searcher(self.s, self.store, self.embedder)
            self.loaded_in_s = round(time.time() - t0, 2)
            log.info("model %s on %s ready in %.1fs; OCR=%s", self.embedder.name,
                     getattr(self.embedder, "device", "?"), self.loaded_in_s, self.ocr.name)
        except Exception as e:  # surfaced through /api/status
            log.exception("startup failed")
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.ready.set()


def create_app(settings: Settings | None = None, embedder=None, ocr=None, load_sync: bool = False) -> FastAPI:
    settings = settings or Settings()
    svc = Service(settings, embedder, ocr)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_sync:
            svc.load()
        else:
            threading.Thread(target=svc.load, name="timelens-load", daemon=True).start()
        yield

    app = FastAPI(title="Time Lens", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.svc = svc
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def origin_guard(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin not in settings.allowed_origins:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        resp = await call_next(request)
        if origin:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
        return resp

    @app.options("/{rest:path}")
    async def preflight(request: Request, rest: str):
        return JSONResponse({}, headers={
            "Access-Control-Allow-Methods": "GET, POST, DELETE",
            "Access-Control-Allow-Headers": "Authorization, Content-Type, X-TimeLens-Meta",
            "Access-Control-Max-Age": "600"})

    def auth(request: Request) -> Service:
        if request.headers.get("authorization", "") != f"Bearer {svc.token}":
            raise HTTPException(401, "missing or wrong token (see TIMELENS_HOME/token)")
        return svc

    def ready(s: Service = Depends(auth)) -> Service:
        if not s.ready.wait(timeout=0.01) or s.searcher is None:
            raise HTTPException(503, s.error or "model loading")
        return s

    @app.get("/api/ping")
    def ping():
        return {"ok": True, "service": "time-lens", "ready": svc.ready.is_set() and svc.error is None}

    @app.get("/api/status")
    def status(s: Service = Depends(auth)):
        out = {"ready": s.ready.is_set() and s.error is None, "error": s.error, "model": s.s.model,
               "load_seconds": s.loaded_in_s}
        if s.searcher:
            out.update(model=s.embedder.name, device=getattr(s.embedder, "device", None), ocr=s.ocr.name,
                       queue=s.ingestor.q.qsize(), ingest=s.ingestor.stats, **s.store.stats())
        return out

    @app.post("/api/frames", status_code=202)
    async def frames(request: Request, s: Service = Depends(ready)):
        meta = _meta(request)
        body = await request.body()
        if not body or len(body) > settings.max_upload_bytes:
            raise HTTPException(413, "empty or oversized image")
        if not body.startswith(b"\xff\xd8"):
            raise HTTPException(415, "expected image/jpeg")
        try:
            s.ingestor.submit_frame(meta, body)
        except Exception:
            raise HTTPException(429, "ingest queue full")
        return {"queued": s.ingestor.q.qsize()}

    @app.post("/api/heartbeat", status_code=202)
    async def heartbeat(request: Request, s: Service = Depends(ready)):
        meta = _meta(request, body=await request.json())
        need = s.ingestor.wants_frame(meta.video_key)
        s.ingestor.submit_heartbeat(meta)
        return {"need_frame": need}

    @app.get("/api/search")
    def search(q: str, limit: int = 10, s: Service = Depends(ready)):
        if not q.strip():
            raise HTTPException(400, "empty query")
        return s.searcher.search(q[:300], max(1, min(limit, 50)))

    @app.get("/api/videos")
    def videos(s: Service = Depends(ready)):
        return {"videos": s.store.list_videos()}

    @app.delete("/api/videos/{video_id}")
    def delete_video(video_id: int, s: Service = Depends(ready)):
        v = s.store.get_video(video_id)
        if not v:
            raise HTTPException(404, "no such video")
        s.ingestor.drain(timeout=5)
        s.ingestor.open.pop(v["video_key"], None)
        s.store.delete_video(video_id)
        return {"deleted": video_id, "video_key": v["video_key"]}

    @app.get("/api/thumbs/{segment_id}")
    def thumb(segment_id: int, s: Service = Depends(ready)):
        p = s.store.thumb_path(segment_id)
        if not p:
            raise HTTPException(404, "no thumbnail")
        return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "private, max-age=86400"})

    return app


def _meta(request: Request, body: dict | None = None) -> FrameMeta:
    try:
        raw = body if body is not None else json.loads(urllib.parse.unquote(request.headers["x-timelens-meta"]))
        return FrameMeta.from_dict(raw)
    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(400, f"bad frame metadata: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Time Lens local service")
    ap.add_argument("--fake-model", action="store_true", help="use the test embedder/OCR (no weights)")
    ap.add_argument("--print-token", action="store_true", help="print the pairing token and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    s = Settings()
    if args.print_token:
        print(s.token())
        return
    app = create_app(s, *( (FakeEmbedder(), FakeOCR()) if args.fake_model else (None, None)))
    print(f"Time Lens service on http://{s.host}:{s.port}  data: {s.home}")
    print(f"Pairing token (paste into the extension popup once): {s.token()}")
    uvicorn.run(app, host=s.host, port=s.port, log_level="warning")


if __name__ == "__main__":
    main()
