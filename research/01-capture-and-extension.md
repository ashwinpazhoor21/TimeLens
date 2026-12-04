# Time Lens research 01: frame capture and extension plumbing

Date: 2026-12-01. Target: Chrome 158 (branded) on macOS 26.3, M2 Max. Research only, nothing implemented.

Evidence legend:
- [V] verified this session against a primary source (developer.chrome.com, W3C/WICG spec, Chromium `main`
  source read on 2026-12-01, or a direct `curl` of the site).
- [S] secondary source only (blog, third-party repo/issue); plausible, not confirmed by a primary source.
- [U] not verified; from prior knowledge or inference. Needs an empirical check before relying on it.

Nothing here was tested in a running Chrome 158. Chromium `main` is slightly ahead of 158, and several key
behaviours below are implementation details rather than API contracts. The "Empirical checks" list near the end
says exactly what to confirm on the real machine first.

---

## 1. Frame capture options

### 1.0 Headline finding: `new VideoFrame(video)` gives pixels and their timestamp atomically

- [V] WebCodecs spec, `VideoFrame(image, init)` with an `HTMLVideoElement`: "Let currentPlaybackFrame be the
  VideoFrame at the current playback position", then "Initialize Frame From Other Frame", which says "If timestamp
  exists in init, assign it ... Otherwise, assign otherFrame's timestamp". `timestamp` is not required in `init`
  for a video element (it is for canvas/ImageBitmap). https://w3c.github.io/webcodecs/#videoframe-constructors
- [V] Chromium `third_party/blink/renderer/modules/webcodecs/video_frame.cc`: "Special case <video> and VideoFrame
  to directly use the underlying frame." It calls `wmp->GetCurrentFrameThenUpdate()` and keeps the media frame's
  own timestamp when `init.timestamp` is absent. So this is a reference to the decoder's frame, not a copy.
- Consequence: `vf.timestamp` (microseconds) is the presentation timestamp of exactly the pixels held. There is no
  race between reading `video.currentTime` and drawing. Comparing `vf.timestamp / 1e6` with `video.currentTime`
  also detects stale frames (see 1.2). This removes the need for `requestVideoFrameCallback` for pairing.
- [U] That `vf.timestamp` is on the same timeline as `video.currentTime` for YouTube's MSE streams is expected
  (rVFC `mediaTime` is defined the same way) but must be confirmed empirically.

### 1.1 Option comparison

| Option | Timestamp accuracy | Cost per sample | Hidden tab | Cross-origin (tainted) video | DRM/EME | Limits / prompts |
|---|---|---|---|---|---|---|
| (e) `new VideoFrame(video)` then `drawImage(vf, 0,0,w,h)` on an OffscreenCanvas, `convertToBlob` | Exact frame PTS, atomic | Wrap is zero-copy; one GPU scale; one readback at output size; one JPEG encode | Yes, with keep-warm (1.2) | Throws `SecurityError` | Throws `InvalidStateError` | None |
| (a) `ctx.drawImage(video)` + `toBlob`, or `createImageBitmap(video, {resizeWidth})` | `currentTime` read alongside; can be stale or off by a frame | Same as (e) | Yes, same caveat, but staleness is undetectable | Draws, then `toBlob` throws `SecurityError` | Blank | None |
| (b) `requestVideoFrameCallback` | Exact `mediaTime`, best-effort, can be one vsync late | Negligible | No, does not fire | n/a (metadata only) | n/a | None |
| (c) `tabs.captureVisibleTab` | Out-of-band `currentTime`, roughly +/-100-300 ms | Whole window at device pixels, encoded in the browser process, returned as a base64 data URL, then crop and re-encode | No (active tab of a window only) | Works | Black for hardware-protected content [U] | 2 calls/s; `<all_urls>` or `activeTab` |
| (d) `tabCapture` + offscreen doc + `MediaStreamTrackProcessor` | Capture-time stamps, not media time; out-of-band `currentTime` | Continuous capture pipeline; heavy | Yes [S] | Works | Black [U] | Needs extension invocation; mutes tab audio unless re-routed |

Evidence:
- [V] MSE never taints: `HTMLMediaElement::IsMediaDataCorsSameOrigin()` contains "MSE content is always same origin
  since it must be provided by JS." YouTube plays through MSE, so its canvas is readable. Other MSE players
  (hls.js, dash.js, Shaka, video.js VHS) are readable for the same reason.
- [V] Tainted source: `VideoFrame::Create` throws "VideoFrames can't be created from tainted sources."
  `HTMLVideoElement::WouldTaintOrigin()` is `!IsMediaDataCorsSameOrigin()`.
- [V] DRM: `WebMediaPlayerImpl::GetCurrentFrameFromCompositor()` starts with "We can't copy from protected frames.
  if (cdm_context_ref_) return nullptr;". With a CDM attached, `new VideoFrame(video)` fails with
  `InvalidStateError` ("Invalid source state"). This is a clean, detectable failure to show as a limitation.
- [V] `VideoFrame.copyTo()` can crop (`rect`) and convert format, but cannot downscale, and there is no JPEG
  encoder for raw planes. It reads back the full-resolution frame (1920x1080 NV12 is about 3.1 MB) and still needs
  a canvas to encode. It is not cheaper than the canvas path for this use.
- [V] `captureVisibleTab`: `MAX_CAPTURE_VISIBLE_TAB_CALLS_PER_SECOND` is 2; "expensive and should not be called
  too often"; "the extension must have either the `<all_urls>` permission or the `activeTab` permission" (the
  permissions section also accepts host permissions for the tab's site); it captures "the visible area of the
  currently active tab in the specified window". https://developer.chrome.com/docs/extensions/reference/api/tabs
- [V] `tabCapture`: "can only be called after the user invokes an extension"; stream IDs are single-use and expire
  in a few seconds; a service-worker-obtained ID can be used in an offscreen document (Chrome 116+); "Capture is
  maintained across page navigations within the tab"; "audio in that tab will no longer be played to the user"
  unless routed through an `AudioContext`. https://developer.chrome.com/docs/extensions/reference/api/tabCapture
- [V] rVFC runs inside "update the rendering", just before rAF callbacks; `mediaTime` is "the media presentation
  timestamp (PTS) in seconds of the frame presented"; callbacks "can occasionally be fired one v-sync late".
  https://wicg.github.io/video-rvfc/ . Chromium schedules it through
  `ScriptedAnimationController::ScheduleVideoFrameCallbacksExecution` (same machinery as rAF) [V].
  [S] Several projects report it never arriving while a Chrome tab is hidden.

Recommendation: use (e) as the only capture path in v1. Treat `SecurityError` (tainted) and `InvalidStateError`
with a CDM (DRM) as explicit "cannot index this video" limitations. (c) is a possible later fallback for tainted
video while the tab is visible. (d) is overkill for one frame every few seconds and has the weakest pairing.

### 1.2 Hidden tabs: the main source of misleading timestamps

[V] `WebMediaPlayerImpl::UpdateBackgroundVideoOptimizationState()` in
`third_party/blink/renderer/platform/media/web_media_player_impl.cc`:
- When the page becomes hidden, Chrome either pauses the video (`ShouldPausePlaybackWhenHidden()`, which is true
  when there is no unmuted audio to preserve) or schedules `DisableVideoTrackIfNeeded` after `base::Seconds(10)`.
- `ShouldDisableVideoWhenHidden()` is true for audio+video media that is not "streaming", not in
  Picture-in-Picture, not "being captured", and whose average keyframe distance is below
  `kMaxKeyframeDistanceToDisableBackgroundVideo = base::Milliseconds(5500)` ("Allow background video tracks with
  ~5 second keyframes ... to be disabled to save resources").
- `DemuxerManager::IsStreaming()` is `data_source_info_->IsStreaming() || !demuxer_->IsSeekable()`, so a normal
  seekable MSE video such as a YouTube lecture is eligible. [U] YouTube's actual keyframe spacing was not measured.
- With the video track disabled, audio keeps playing and `currentTime` keeps advancing, but the picture is frozen.
  `drawImage(video)` paired with `video.currentTime` would then save an old slide under a new timestamp.

[V] The same file provides the escape hatch. Both functions return false when `IsVideoBeingCaptured()`:
`return tick_clock_->NowTicks() - last_frame_request_time_ < base::Seconds(5);` ("5 seconds chosen arbitrarily
since most videos are never captured"). `last_frame_request_time_` is set in `WebMediaPlayerImpl::Paint()` (the
canvas `drawImage` path) and in `GetCurrentFrameThenUpdate()` (the `VideoFrame` path).

Consequences for the design:
- Request a frame at least every 4 s of wall-clock time while indexing. A keep-warm call
  `new VideoFrame(video).close()` is enough and copies no pixels. This should keep the video track decoding in a
  hidden tab. This is an implementation detail and is the first thing to verify on Chrome 158.
- Never trust `currentTime` for the stored timestamp. Store `vf.timestamp`, and drop the sample when
  `|vf.timestamp/1e6 - video.currentTime|` exceeds a tolerance (suggested 0.5 s; the compositor's background
  refresh is coarser than 60 Hz [U]). After several consecutive drops, show "video frames are not updating in the
  background; bring the tab to the front".
- "Hidden" on macOS also covers a fully occluded window, not only a background tab or minimised window [S]
  (Electron and Chromium occlusion-tracker discussions; Chromium issue 448103577 describes occlusion bugs on
  macOS 26, including a frontmost tab stuck at `hidden`).

### 1.3 Memory traffic and resolution

Estimates only (arithmetic, not measured):
- Path (e) at 1280x720 output from a 1080p source: wrap 0 bytes; GPU scale writes 3.7 MB; readback 3.7 MB; JPEG at
  quality 0.85 is roughly 100-200 KB for slide content; the message to the service worker and the HTTP POST each
  copy that 100-200 KB once or twice. Total is under 10 MB per sample, about 3 MB/s at one sample per 3 s. At
  1920x1080 output it is about 17 MB per sample. Both are negligible on this machine.
- `captureVisibleTab` on a 3024x1964 display reads back about 24 MB, encodes the whole window, base64-expands it by
  a third, and then needs a decode, crop and re-encode. Several times the traffic, plus browser-process CPU.
- `tabCapture` runs a continuous capture pipeline regardless of the sampling rate.

So option (e) is the lowest-traffic choice, and at this sampling rate memory bandwidth is not the constraint. The
real costs are the JPEG encode in the page and the embedding and OCR on the service. The biggest saving is not
sending unchanged frames: lecture slides stay still for tens of seconds. Draw the same `VideoFrame` to a tiny
canvas (for example 32x18), compare with the last sent frame, and when unchanged send only a small JSON heartbeat
("frame N still showing at t") so the service extends the time range instead of re-embedding and re-running OCR.

Resolution:
- (i) 256 px embedding model: anything at or above about 384 px on the long edge is sufficient; the service
  downsizes anyway. No reason to send a separate small image.
- (ii) OCR of slides and code: resolution matters. 1280x720 is adequate for slide titles and bullets; small code
  fonts in 1080p recordings degrade when halved. Recommendation: send one JPEG, long edge
  `min(video.videoWidth, 1920)`, never upscaled, quality about 0.85, and record `videoWidth x videoHeight` with
  each frame. Offer a 1280 cap as a setting. Show a note when the decoded stream is below 720p, since YouTube's
  automatic quality depends on player size and bandwidth and OCR will be unreliable.
- [U] JPEG versus WebP encode cost in `convertToBlob` was not measured; JPEG is the safe default.

---

## 2. Timers and events in background tabs

- [V] Timer throttling (https://developer.chrome.com/blog/timer-throttling-in-chrome-88): minimal throttling when
  "The page is visible" or "The page has made noises in the past 30 seconds"; otherwise timers are checked once
  per second; intensive throttling (once per minute) only when the page has been hidden more than 5 minutes, the
  chain count is 5 or more, the page has been silent at least 30 s, and WebRTC is not in use. An audible lecture
  in a hidden tab is therefore not throttled; a muted one is.
- [V] rAF and rVFC do not run for hidden pages (section 1.1).
- [V] `timeupdate` is driven by `playback_progress_timer_` in `html_media_element.cc`
  (`kMaxTimeupdateEventFrequency`, 250 ms) on `TaskType::kInternalMedia`, and events are queued on
  `TaskType::kMediaElementEvent`. In `frame_scheduler_impl.cc` both map to `PausableTaskQueueTraits()`, while only
  `kJavascriptTimerDelayed*` map to `ThrottleableTaskQueueTraits()`. So `timeupdate` should keep firing about four
  times a second in a hidden tab while media plays. [U] Not confirmed in a running browser.
- Content scripts share the page's main thread, so their `setInterval` is throttled exactly like the page's.

Recommended trigger (keyed on media time):
- Listen on the chosen `<video>` for `timeupdate`, `seeking`, `seeked`, `pause`, `playing`, `ratechange`,
  `loadstart`, `emptied`, `loadeddata`, `durationchange`.
- On each `timeupdate`, compute `bucket = Math.floor(video.currentTime / N)` with N = 3 media seconds. Capture
  when the bucket differs from the last captured bucket. This follows `playbackRate` automatically, takes no
  samples while paused, and resamples after a seek because the bucket changes.
- On `seeking`, suspend. After `seeked`, capture on the next `timeupdate` once `!video.seeking`, and only accept
  the frame if its PTS is within tolerance of `currentTime`.
- Wall-clock keep-warm: on any `timeupdate`, if more than 3 s have passed since the last frame request, call
  `new VideoFrame(video).close()`. This covers slow playback rates (N media seconds can exceed 5 wall seconds).
- Do not use rVFC as the trigger; it stops when hidden. Do not use `setInterval` as the primary trigger.

---

## 3. YouTube specifics

Primary evidence here is SponsorBlock's shared module, read today:
https://github.com/ajayyy/maze-utils/blob/master/src/video.ts and `src/injected/document.ts`.

Identity of the current video:
- [V] SponsorBlock's main-world script uses `document.getElementById("movie_player")`, calls
  `playerClient.getVideoData()` (fields used: `video_id`, `isLive`, `isPremiere`), `playerClient.isInline()` for
  hover-preview players, `getCurrentTime()` and `getPlayerState()`. It listens on `document` for
  `yt-player-updated`, `yt-navigate-start` and `yt-navigate-finish`, and on the player for `onAdStart` and
  `onAdFinish`. Its content-script side also uses the Navigation API `navigate` event and a `MutationObserver` on
  `.html5-video-container`.
- [V] URL forms it parses: `/watch?v=`, `/shorts/ID`, `/embed/ID`, `/live/ID`; IDs are 11 characters.
- [V] Element choice: visible `<video>`; when `.miniplayer video` exists it prefers a visible one outside it.
- [S] `getVideoData()` and other player methods are `undefined` from the isolated world; a page-world script is
  required (youtube-auto-skip v1.4.6 release notes). This matches how isolated worlds work.
- [U] `yt-page-data-updated` and the `ytd-watch-flexy[video-id]` attribute were not verified for late 2026. Use
  them only as extra agreement signals, never as the sole source.

Main world versus isolated world:
- [V] `content_scripts[].world` accepts `"ISOLATED"` (default) or `"MAIN"`; docs warn "The host page can access and
  interfere with the injected script." https://developer.chrome.com/docs/extensions/reference/manifest/content-scripts
- Recommended bridge: a small `"world": "MAIN"` script at `document_start` that only answers queries. The isolated
  script calls `document.dispatchEvent(new CustomEvent("timelens:q"))`; the main-world listener runs
  synchronously and writes a JSON string (`video_id`, `title`, `author`, `isLive`, `isInline`, player
  `getCurrentTime()`, `getPlayerState()`, ad flag) to an attribute on `document.documentElement`; the isolated
  script reads it immediately after `dispatchEvent` returns. Doing this in the same task as `new VideoFrame(video)`
  makes (pixels, PTS, video id) one atomic tuple. [U] Synchronous cross-world event dispatch is long-standing
  behaviour but was not re-verified; pass only strings, and validate them as untrusted input.

Navigation race:
- The URL, the page metadata and the `<video>` source change at different moments, and the same `<video>` element
  is reused. Do not depend on event order. Keep a session epoch and only record when all of these agree:
  the `v` parameter (or path ID), `getVideoData().video_id`, a `loadeddata` seen since the last
  `loadstart`/`emptied` on the element, player state playing, not inline, not an ad. Any `yt-navigate-start`,
  `loadstart`, `emptied` or id mismatch bumps the epoch and suspends capture until agreement returns.
- `document.title` lags navigation; take the title from `getVideoData().title` in the same bridge call.

Ads:
- [S] `#movie_player` still carries `ad-showing` and `ad-interrupting` during ads (captured 2026-10-21 in a
  third-party issue); `.ytp-ad-player-overlay` is a further signal; during an ad `getVideoData()` can report the
  ad's own id and length. Skip capture when any ad signal is present or the player id differs from the session id.
- [V] SponsorBlock handles server-stitched ads: it intercepts objects with `namespace === 'ssap'`, sends an
  `adDuration`, and subtracts it in `getCurrentTime()`; it also has a `currentTimeWrong` check comparing
  `playerClient.getCurrentTime()` with `video.currentTime`. So raw `video.currentTime` (and therefore frame PTS)
  can be offset from content time. Mitigation: in the bridge call read both `player.getCurrentTime()` and
  `video.currentTime`; `delta = video.currentTime - player.getCurrentTime()`; store `pts - delta`; if `delta` is
  not stable across two consecutive samples, drop the sample. [U] How widely stitched ads are served is unknown.

Live, Shorts, mini-player:
- [V] IFrame API docs: for live streams `getDuration()` "will return the elapsed time since the live video stream
  began". Live and DVR positions are not stable deep-link targets. Recommendation: when `getVideoData().isLive`
  is true or `video.duration` is not finite, do not index and show a limitation.
- Shorts and hover previews: index only when the path is `/watch` (optionally `/live/ID` once it is a VOD) and
  `isInline()` is false. Show a limitation on `/shorts/`.
- Mini-player: the URL loses `v=` while the same video keeps playing. Continue only while
  `getVideoData().video_id` equals the session id; otherwise suspend.

Deep link back:
- Existing tab: `chrome.scripting.executeScript({target: {tabId}, world: "MAIN", func: t =>
  document.getElementById("movie_player").seekTo(t, true), args: [t]})`, then activate the tab and focus its
  window. [V] Docs: `seekTo(seconds, allowSeekAhead)`; "The player will advance to the closest keyframe before
  that time unless the player has already downloaded the portion"; "If the player is paused ... it will remain
  paused". https://developers.google.com/youtube/iframe_api_reference
- New tab: `https://www.youtube.com/watch?v=ID&t=<floor(seconds)>s`. [U] Fractional `t` values are assumed to be
  truncated; store exact seconds and send whole seconds, then refine with `seekTo` once the content script loads.
- Verify the tab still shows the stored video id before seeking; otherwise open a new tab.

---

## 4. Transport to the local service

- [V] Service worker lifetime: terminated "After 30 seconds of inactivity. Receiving an event or calling an
  extension API resets this timer", when one event or API call exceeds 5 minutes, or "When a fetch() response
  takes more than 30 seconds to arrive". Port messages keep it alive (Chrome 114+); WebSocket traffic does too
  (116+); `connectNative` does (105+).
  https://developer.chrome.com/docs/extensions/develop/concepts/service-workers/lifecycle
- [V] Messaging: default serialisation is JSON; Chrome 148+ supports
  `"message_serialization": "structured_clone"` in the manifest, with `Blob` and `File` listed as supported, typed
  arrays copied rather than transferred, no `SharedArrayBuffer`, and native messaging staying JSON.
  https://developer.chrome.com/blog/structured-clone-messaging . [S] The 64 MiB per-message cap still applies.
- [V] Local Network Access prompt launched in Chrome 142 for requests from public sites to local or loopback
  addresses; the official post does not mention extensions. https://developer.chrome.com/blog/local-network-access
- [S] Google's LNA adoption guide is quoted as saying "extensions that have the necessary host permissions are
  allowed to make local network requests" and "We do not currently have plans to apply LNA restrictions to
  extensions" (via https://extensionlaunch.com/blog/chrome-local-network-access-extensions). A third-party test on
  Chrome for Testing 155 found service worker, offscreen document and extension pages all prompt-free. Content
  script requests are made on behalf of the page's origin, so a content-script `fetch` to 127.0.0.1 would be
  subject to the page's CORS and to the LNA prompt for youtube.com. Later milestones: 145 split the permission,
  147 added WebSocket checks, 156 removed the temporary enterprise opt-out.

Recommendation:
- Content script captures and encodes, then sends `{meta, blob}` to the service worker with
  `chrome.runtime.sendMessage` under structured-clone serialisation (Chrome 158 qualifies). Fallback if `Blob`
  does not survive in practice: `Uint8Array`. Avoid base64 (a third larger, extra string copies).
- Service worker does `fetch("http://127.0.0.1:<port>/v1/frames", {method: "POST", body: FormData})`. Declare
  `"host_permissions": ["http://127.0.0.1/*"]`. Use the literal `127.0.0.1`, not `localhost`. Never fetch from
  the content script.
- The service must answer quickly (queue the embedding and OCR, return 202) to stay well inside the 30 s fetch
  limit. The service worker replies to the content script after the POST resolves, and the content script keeps
  at most two frames in flight and counts drops, so a slow service cannot build an unbounded queue.
- Keep no state in service-worker globals; use `chrome.storage.session`. The worker will be stopped during long
  pauses and restarted by the next message.
- Authentication: the service binds 127.0.0.1 only; requires `Authorization: Bearer <token>` (random token
  generated on first run, stored with mode 0600, pasted once into the extension's options page and kept in
  `chrome.storage.local`); rejects any request whose `Origin` is present and not `chrome-extension://<id>`;
  checks `Host` is `127.0.0.1:<port>` (DNS rebinding); sends no wildcard CORS headers. Pin the extension id with
  a `key` in `manifest.json`, since an unpacked extension's id otherwise depends on its directory path.
  [U] That the service worker's POST carries `Origin: chrome-extension://<id>` should be confirmed by logging.
- Alternatives considered: Native Messaging (JSON only, 1 MB host-to-Chrome limit, host manifest install; no open
  port, but worse for binary frames); WebSocket from an offscreen document (keeps a connection and state alive;
  unnecessary at this rate); extension-origin iframe in the page with transferable `ArrayBuffer` (fewest copies,
  more moving parts). None is worth it for roughly 150 KB every few seconds.

---

## 5. Generic HTML5 video sites

- Choosing the element: among `<video>` elements (including open shadow roots) with `readyState >= 2`, prefer
  playing, unmuted, largest visible area, longest duration; ignore tiny or muted autoplay elements. Re-evaluate on
  `play`/`playing` captured at the document (`addEventListener("playing", h, true)`; media events do not bubble).
- Iframes: declare the content script with `all_frames: true` and `match_origin_as_fallback: true`; each frame
  handles its own videos and reports through the service worker, which records the top-level tab URL and title
  from `sender.tab` plus the frame URL. This needs host permissions that cover the embed origins.
  [U] Whether `activeTab` alone covers cross-origin subframes was not verified; `optional_host_permissions`
  requested from the popup click is the safer design.
- Taint: `new VideoFrame(video)` throwing `SecurityError` is the detection. Do not set `video.crossOrigin` and
  reload the media: it interrupts playback and fails when the final response lacks CORS headers. Show a limitation
  (optionally fall back to `captureVisibleTab` while the tab is visible, with `currentTime` read before and after
  the call and the sample dropped if they differ by more than about 0.3 s of media time).
- Deep link for generic sites: seek the existing tab with `video.currentTime = t`; for a reopened page, keep a
  pending seek keyed by tab id and apply it when the content script finds the same video (matched by
  `currentSrc` or duration). Media-fragment `#t=` only works on direct media URLs.

Test targets (checked with `curl` today unless marked):
- Local fixture page (recommended primary second target): a same-origin WebM (VP9/Opus) with a burned-in running
  timecode, served by the test harness. OCR of the stored frame gives ground truth for the stored timestamp, and
  it has no bot checks, ads or network variance. A second fixture should swap an MSE source and the URL in place
  to imitate YouTube's same-tab navigation.
- Wikimedia Commons file pages (recommended public target, with a caveat): [V] the `<video>` has no `crossorigin`
  attribute and its sources are on `upload.wikimedia.org`; the first `<source>` is a DASH manifest
  (`application/dash+xml`) and later ones are plain WebM. `upload.wikimedia.org` sends
  `access-control-allow-origin: *`. [U] If the player uses the DASH source through MSE the canvas is readable; if
  it plays the plain cross-origin WebM it is tainted. Check `video.currentSrc.startsWith("blob:")` in the browser.
- media.ccc.de: [V] `<video>` without `crossorigin`, sources on `cdn.media.ccc.de`, which redirects to a mirror
  whose final response showed no CORS header. Tainted. Good target for the limitation path.
- archive.org: [V] media redirects from `archive.org/download/...` to a `dn*.archive.org` host; the redirect has
  `Access-Control-Allow-Origin: *` but the final response showed none. Treat as tainted.
- MIT OCW: [U] lecture pages embed YouTube in an iframe; useful for the embedded-player and `all_frames` path.
- Vimeo embeds: [U] cross-origin `player.vimeo.com` iframe using MSE; expected readable from a content script in
  that frame; DRM only on some paid content.

---

## 6. Loading the unpacked extension for automated tests

- [V] Playwright docs: "Extensions only work in Chromium when launched with a persistent context"; Google Chrome
  and Microsoft Edge "removed the command-line flags needed to side-load extensions"; use the bundled browser with
  `channel: "chromium"` (which also allows headless) and
  `--disable-extensions-except=<path>` plus `--load-extension=<path>`. Get the worker from
  `context.serviceWorkers()` or `waitForEvent("serviceworker")`; the extension id is
  `serviceWorker.url().split("/")[2]`; popups are tested by navigating to
  `chrome-extension://<id>/popup.html`. The worker handle survives restarts; in-flight `evaluate()` calls throw
  "Service worker restarted". https://playwright.dev/docs/chrome-extensions
- [S] Branded Chrome ignores `--load-extension` from 137 and `--disable-extensions-except` from 139; Chromium and
  Chrome for Testing are exempt. Playwright 1.57+ bundles Chrome for Testing.
- [V] CDP `Extensions` domain (experimental): `loadUnpacked {path}` returns the id; `triggerAction {id, targetId}`
  "Runs an extension default action"; also `getExtensions`, `uninstall`, storage helpers.
  https://github.com/ChromeDevTools/devtools-protocol/blob/master/pdl/domains/Extensions.pdl
  [S] These need `--remote-debugging-pipe` together with `--enable-unsafe-extension-debugging`, and reports
  conflict on whether Playwright can reach a browser-level session for them on branded Chrome.

Recommendation:
- Automated end-to-end tests: Playwright (Python, to match the service) with `launch_persistent_context`,
  `channel="chromium"`, the two flags above, and local fixture pages.
- Starting indexing in tests: make the popup button send one message (`{type: "start", tabId}`) and have tests
  send the same message through `service_worker.evaluate(...)`, or open
  `chrome-extension://<id>/popup.html?tabId=<n>` as a page and click the button. The popup must accept an explicit
  tab id, because opened as a page `tabs.query({active: true})` returns the popup itself. Keep one headed smoke
  test of the real toolbar click using `chrome.action.openPopup()` or CDP `Extensions.triggerAction`.
  This argues for host permissions rather than relying only on `activeTab`, which is granted only by a real
  user invocation.
- Real branded Chrome 158: load once by hand through `chrome://extensions` (Developer mode, Load unpacked) for
  manual acceptance; do not build the automated suite on it.
- YouTube in Playwright's browser: [S] Chrome for Testing includes H.264/AAC but not Widevine; YouTube also serves
  VP9/AV1 with Opus, so ordinary videos should play. [U] Not tested. Expect bot checks ("Sign in to confirm
  you're not a bot"), consent pages, ads and autoplay policy to make it flaky; extensions do not run in the
  default headless shell, so use `channel="chromium"`. Keep live YouTube as a small opt-in smoke test, not a gate.

---

## Recommended design

- Capture: in the isolated-world content script, `const vf = new VideoFrame(video)`; read `vf.timestamp`; draw
  with `ctx.drawImage(vf, 0, 0, w, h)` on a reused `OffscreenCanvas`; `vf.close()` immediately;
  `convertToBlob({type: "image/jpeg", quality: 0.85})`. Long edge `min(videoWidth, 1920)`, never upscaled.
- Stored timestamp: `vf.timestamp / 1e6`, corrected on YouTube by `video.currentTime - player.getCurrentTime()`.
  Never store `video.currentTime` itself.
- Accept a sample only if: `!video.seeking`, `readyState >= 2`, `|pts - currentTime| <= 0.5 s`, `loadeddata` seen
  since the last `loadstart`/`emptied`, session epoch unchanged, and on YouTube: ids agree, not an ad, not live,
  not inline, path is `/watch`. Otherwise drop and count; surface a limitation after repeated drops.
- Trigger: `timeupdate`, sampling when `floor(currentTime / 3)` changes; resample after `seeked`. Wall-clock
  keep-warm `new VideoFrame(video).close()` whenever 3 s pass without a frame request.
- De-duplicate: compare a 32x18 thumbnail of the same `VideoFrame` with the last sent frame; when unchanged send a
  JSON heartbeat only.
- YouTube bridge: `world: "MAIN"` script answering a synchronous `CustomEvent` query with a JSON string from
  `#movie_player` (`getVideoData()`, `getCurrentTime()`, `getPlayerState()`, `isInline()`, ad classes).
- Transport: `runtime.sendMessage` with `"message_serialization": "structured_clone"` to the service worker,
  which POSTs multipart to `http://127.0.0.1:<port>`; `host_permissions: ["http://127.0.0.1/*"]`; bearer token,
  `Origin` and `Host` checks; `key` in the manifest; at most two frames in flight; service returns 202.
- Limitations shown instead of saving: DRM (`InvalidStateError` with a CDM), tainted cross-origin video
  (`SecurityError`), live streams, Shorts, ads, stale background frames, decoded resolution below 720p (warning).
- Seek back: main-world `movie_player.seekTo(t, true)` on a tab still showing that id; else open
  `watch?v=ID&t=<floor(t)>s`. Generic sites: `video.currentTime = t` or a pending seek applied after load.
- Tests: Playwright persistent context with `channel="chromium"`; fixture video with burned-in timecode as the
  accuracy oracle; message-based start hook; live YouTube as an opt-in smoke test.

## Empirical checks to run first (on the real Chrome 158)

1. On a YouTube watch page: `new VideoFrame(video).timestamp / 1e6` versus `video.currentTime` while playing,
   paused, after a seek, and at 2x speed.
2. Hide the tab for 60 s with audio playing, with and without a frame request every 3 s; confirm whether the
   frame PTS keeps advancing, and that `timeupdate` continues at about 4 Hz.
3. Repeat with the Chrome window fully covered by another app, and with the video muted.
4. Send a `Blob` through `runtime.sendMessage` with structured-clone serialisation; log the `Origin` header the
   service receives; confirm no Local Network Access prompt.
5. Confirm synchronous main-world bridging and the fields of `getVideoData()`; watch an ad break for the classes
   and for any `currentTime` offset.

## Risks / unknowns

- Background capture depends on an undocumented 5 s "being captured" heuristic in Chromium. If it changes, hidden
  tabs produce stale frames. The PTS check prevents wrong timestamps but indexing would silently lose coverage, so
  the UI must report dropped-sample counts.
- macOS occlusion makes "hidden" more common than tab switching alone, and macOS 26 occlusion tracking has had
  recent bugs [S].
- YouTube internals (`getVideoData`, event names, ad classes, stitched-ad offsets) are undocumented and change
  without notice. The agreement-of-signals gate fails closed (no samples), which is the right failure but may look
  like "indexing stopped".
- Stitched ads: the content-time correction is inferred from SponsorBlock's handling and has not been observed
  directly.
- Extension exemption from Local Network Access rests on a Google document quoted second-hand and one third-party
  test; Google's wording is "currently".
- Structured-clone messaging is new (Chrome 148); `Blob` support between content script and service worker is
  documented but untested here.
- Muted playback in a hidden tab: Chrome may pause it, and timers are throttled; expect gaps.
- The Wikimedia Commons target may turn out to be tainted; the local fixture is the dependable target.
- Playwright against live YouTube is likely flaky; codec and bot-check behaviour was not tested.
- Cost figures in section 1.3 are arithmetic estimates, not measurements.

## Sources

- https://developer.chrome.com/docs/extensions/reference/api/tabs
- https://developer.chrome.com/docs/extensions/reference/api/tabCapture
- https://developer.chrome.com/docs/extensions/reference/manifest/content-scripts
- https://developer.chrome.com/docs/extensions/develop/concepts/service-workers/lifecycle
- https://developer.chrome.com/blog/structured-clone-messaging
- https://developer.chrome.com/blog/timer-throttling-in-chrome-88
- https://developer.chrome.com/blog/local-network-access
- https://w3c.github.io/webcodecs/ and https://wicg.github.io/video-rvfc/
- Chromium `main` (https://github.com/chromium/chromium):
  `third_party/blink/renderer/platform/media/web_media_player_impl.{cc,h}`,
  `third_party/blink/renderer/modules/webcodecs/video_frame.cc`,
  `third_party/blink/renderer/core/html/media/html_media_element.cc`,
  `third_party/blink/renderer/core/html/media/html_video_element.cc`,
  `third_party/blink/renderer/modules/video_rvfc/video_frame_callback_requester_impl.cc`,
  `third_party/blink/renderer/platform/scheduler/main_thread/frame_scheduler_impl.cc`,
  `media/filters/demuxer_manager.cc`
- https://github.com/ajayyy/maze-utils (`src/video.ts`, `src/injected/document.ts`) and
  https://github.com/ajayyy/SponsorBlock (`src/content.ts`)
- https://developers.google.com/youtube/iframe_api_reference
- https://playwright.dev/docs/chrome-extensions and https://playwright.dev/docs/release-notes
- https://github.com/ChromeDevTools/devtools-protocol/blob/master/pdl/domains/Extensions.pdl
- Secondary: https://extensionlaunch.com/blog/chrome-local-network-access-extensions ,
  https://github.com/cypress-io/cypress/issues/31690 ,
  https://groups.google.com/a/chromium.org/g/chromium-extensions/c/1-g8EFx2BBY ,
  https://github.com/monline-code/youtube-auto-skip/releases/tag/v1.4.6 ,
  https://github.com/CPT-Dawn/Chrono/issues/21 , https://github.com/electron/electron/pull/52390 ,
  https://bugzilla.mozilla.org/show_bug.cgi?id=1344524
