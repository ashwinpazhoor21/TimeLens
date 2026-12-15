# Time Lens — build phases

Each phase lands as its own set of commits (and its own push / PR when the owner approves). A phase is done only
when its "Done when" checks have actually been run.

| Phase | Scope | Done when |
|---|---|---|
| 0. Research & design | `research/` notes, design synthesis, this plan | Design decisions recorded (model: MobileCLIP2-S2 first; index: segments). |
| 1. Local service | FastAPI on 127.0.0.1: SQLite segments schema, in-RAM vector matrix, MobileCLIP2-S2 on MPS (fp16, squash resize), Apple Vision OCR, FTS5, weighted RRF fusion + grouping, delete, token/Host/Origin security | Unit tests pass on synthetic fixtures (fake model); a real-model smoke test embeds and OCRs a rendered slide and finds it by text and by visual query. |
| 2. Extension milestone | MV3 extension: Start/Stop popup + in-page overlay, YouTube main-world bridge, `VideoFrame` capture with PTS check, structured-clone Blob transport, search page, click → seek existing tab or reopen at `&t=` | **Milestone:** one real YouTube lecture indexed, one slide found by search, one click lands on the right timestamp (verified in a real Chromium). |
| 3. User journey & second site | Pause, seek, playback rate, SPA switch to another video, ads/live limitations, an ordinary HTML5 video site, delete, browser restart; Playwright e2e with a burned-in-timecode fixture | The journey in the brief passes end to end, including after a browser restart; tested sites and limitations documented. |
| 4. Evaluation & README | Labelled query set (incl. negatives), Hit@1/3, MRR, warm latency, cost per minute, storage per hour; MobileCLIP2-S2 vs SigLIP 2 bake-off; README with setup, architecture, one success and one failure | Numbers in the README come from runs on this Mac, with hardware and corpus recorded. |
