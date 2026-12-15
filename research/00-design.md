# Time Lens — design synthesis (2026-12-01)

Synthesised from `01-capture-and-extension.md`, `02-models-and-ocr.md`, `03-index-and-retrieval.md`.
Tags in those files: verified / secondary / unverified. Every threshold below is a starting point to tune on
labelled data, not a literature value, unless stated.

## Where the research changed the draft

| Draft (before research) | Change | Why |
|---|---|---|
| Canvas `drawImage(video)` + `video.currentTime` | `new VideoFrame(video)` → reused `OffscreenCanvas` → JPEG; timestamp = frame PTS (`vf.timestamp`), not `currentTime` | Pixels and timestamp come from the same decoded frame (WebCodecs spec + Chromium source). `currentTime` keeps advancing in hidden tabs while the frame goes stale. |
| `setInterval` sampling | `timeupdate`-driven, sample when `floor(t/3)` changes + after `seeked`; drop sample if `|pts − currentTime| > 0.5 s` | Media-time trigger handles pause/rate/seek; timers are throttled in background tabs. The PTS check means a stale frame is dropped, never stored with a wrong time. |
| Base64 data URLs via `sendMessage` | `"message_serialization": "structured_clone"` (Chrome 148+), Blob to the service worker → multipart POST | No base64 inflation/copies. Content scripts never fetch localhost. |
| Open CORS | Bearer token + Host allowlist + Origin allowlist (pinned extension id via manifest `key`) | Any website can otherwise try to hit 127.0.0.1 (DNS rebinding / CSRF). |
| One row per sampled frame | **Segments**: one row per distinct on-screen content `[t_start, t_end]`; change gate in the extension (tiny-thumbnail diff → JSON heartbeat) and on the server (cosine + OCR Jaccard) | Slides average ~75 s on screen → most samples are duplicates. Cuts OCR/embedding work, storage and rank-fusion distortion. Seek target = segment start − pre-roll. |
| Center-crop preprocessing | Squash (or 16:9-native) resize, never crop | Center-crop drops ~44 % of a 16:9 frame. |
| OCR with language correction | Vision accurate, `usesLanguageCorrection=False`, en-US | Faster (151 vs 220 ms on a test slide) and keeps code tokens intact. Single-glyph labels remain a known weakness. |
| Reload whole embedding matrix after every insert | Append-only in-RAM float32 matrix, masked deletes | Draft reload cost 241 ms at 10^5 rows vs 5 ms for the search itself (measured). |
| Plain OR FTS query | Sanitise query (unquoted `T(n)` is an FTS5 syntax error), strip meta-words, porter+unicode61, fuzzy expansion via `fts5vocab` later | Measured locally. Trigram is substring, not fuzzy. |
| RRF only | Weighted RRF with a simple query gate; evaluate convex score fusion on labelled data | Published hybrid results favour tuned score fusion, but all of it is text-to-text. |
| ±20 s greedy merge | Group adjacent segments above 0.6 × peak score, ≤180 s span, ≤3 groups per video in top 10 | Segments already collapse static content. |

## Model choice

- **Start: MobileCLIP2-S2** (open_clip `MobileCLIP2-S2`/`dfndr2b`, 512-d), image tower on PyTorch MPS fp16,
  squash-resize to 256. Already downloaded and measured on this Mac (~28 ms/frame batch 1; ~0.5 GB resident
  with only the image tower on GPU). Weights carry the `apple-amlr` licence tag (fine for a personal/portfolio
  build; matters if redistributed).
- **Challenger: SigLIP 2 B/16 at 384** (`ViT-B-16-SigLIP2-384`, Apache-2.0, 768-d). Published evidence says
  higher resolution helps a lot on text-rich images; heavier text tower (282 M params, loaded lazily).
- Decide with a **bake-off on our own labelled lecture queries** (+ optional LPM/SlideVQA sample), not on
  paper numbers. Core ML / Neural Engine conversion only after the winner is chosen (energy win is plausible but
  unverified on this Mac).
- OCR keyword search matters as much as the visual model: BM25 over OCR beats zero-shot CLIP on slide
  retrieval (SlideVQA, LPM), so fusion is the core design, not an add-on.

## Build order

1. **Milestone 1 (end-to-end):** extension (Start/Stop, YouTube MAIN-world bridge, VideoFrame capture, PTS
   check, overlay status), service (token auth, segments schema, MobileCLIP2-S2 + Vision OCR, FTS5 + weighted
   RRF), search page, click → seek existing tab or reopen `watch?v=ID&t=Ns`. One real YouTube lecture, one slide.
2. Run the "empirical checks" from `01-…md` §Empirical checks on a real Chrome (PTS vs currentTime, hidden-tab
   behaviour, ads, structured-clone Blob, Local Network Access prompt).
3. User journey: pause, seek, 2× speed, switch video in the same tab, delete, browser restart. Second site
   (Wikimedia Commons candidate; local fixture video with burned-in timecode as the timestamp-accuracy oracle).
4. Evaluation set (queries → video + time range, plus negatives); Hit@1/3, MRR, warm latency, cost per minute,
   storage per hour; then the model bake-off and threshold tuning.

## Known risks carried forward

- Background-tab capture depends on an undocumented Chromium heuristic; UI must report dropped samples.
- YouTube internals (`getVideoData`, ad classes) are undocumented; gate fails closed (no samples) rather than
  saving wrong data.
- Local Network Access exemption for extension service workers is second-hand evidence.
- Live YouTube in Playwright may hit ads/bot checks; the fixture video is the dependable automated target.
