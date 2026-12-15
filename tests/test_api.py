import json
import urllib.parse

import pytest
from conftest import slide
from fastapi.testclient import TestClient

from timelens.app import create_app
from timelens.models import FakeEmbedder, FakeOCR

EXT = "chrome-extension://oabjbjochghgblgjekcjeloboefjkhih"


@pytest.fixture
def client(settings):
    app = create_app(settings, FakeEmbedder(), FakeOCR(), load_sync=True)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        c.headers.update({"Authorization": f"Bearer {settings.token()}", "Origin": EXT})
        yield c, app.state.svc


def post_frame(c, t, text, key="yt:xyz", color=(200, 30, 30)):
    m = {"video_key": key, "site": "youtube", "url": f"https://www.youtube.com/watch?v={key[3:]}",
         "title": "Algorithms lecture", "t": t, "duration": 3000}
    return c.post("/api/frames", content=slide(color, text),
                  headers={"Content-Type": "image/jpeg", "X-TimeLens-Meta": urllib.parse.quote(json.dumps(m))})


def test_security_layers(client):
    c, svc = client
    assert c.get("/api/ping", headers={"Authorization": ""}).status_code == 200
    assert c.get("/api/status", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.get("/api/status", headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.get("/api/status", headers={"Host": "evil.example"}).status_code == 400  # DNS-rebinding guard
    assert c.get("/api/status").status_code == 200


def test_frame_upload_search_thumbnail_delete(client):
    c, svc = client
    assert post_frame(c, 61.5, "Red-black trees rotations").status_code == 202
    assert post_frame(c, 0, "x", key="yt:bad").status_code == 202
    bad = c.post("/api/frames", content=b"notajpeg", headers={"X-TimeLens-Meta": urllib.parse.quote(
        json.dumps({"video_key": "k", "url": "u", "t": 1}))})
    assert bad.status_code == 415
    nan = c.post("/api/frames", content=slide((1, 2, 3)), headers={"X-TimeLens-Meta": urllib.parse.quote(
        json.dumps({"video_key": "k", "url": "u", "t": float("nan")}))})
    assert nan.status_code == 400  # never store a misleading timestamp
    assert svc.ingestor.drain()
    r = c.get("/api/search", params={"q": "rotations"}).json()
    top = r["results"][0]
    assert top["video_key"] == "yt:xyz" and top["t"] == 61.5
    th = c.get(f"/api/thumbs/{top['segment_id']}")
    assert th.status_code == 200 and th.headers["content-type"] == "image/webp"
    vids = c.get("/api/videos").json()["videos"]
    vid = next(v["id"] for v in vids if v["video_key"] == "yt:xyz")
    assert c.delete(f"/api/videos/{vid}").status_code == 200
    after = c.get("/api/search", params={"q": "rotations"}).json()
    assert all(r["video_key"] != "yt:xyz" for r in after["results"])
    assert after["low_confidence"]  # only visual-similarity leftovers remain, flagged as such


def test_heartbeat_reports_need_frame(client):
    c, svc = client
    hb = {"video_key": "yt:new", "url": "u", "t": 10}
    assert c.post("/api/heartbeat", json=hb).json() == {"need_frame": False}
    assert svc.ingestor.drain()
    assert c.post("/api/heartbeat", json=hb).json() == {"need_frame": True}
