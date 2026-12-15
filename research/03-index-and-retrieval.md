# 03 — Index and retrieval research (Time Lens)

Date: 2026-12-01. Status: complete for this pass (about 25 web lookups plus local measurements).

Conventions: "[measured]" = measured on this machine (Apple M2 Max, 32 GB, numpy 2.5.5 linked to Accelerate) for
this note; "[primary]" = read from the project's own docs/paper/release page; "[secondary]" = blog or third-party
write-up, not checked against the primary source; "[unverified]" = from memory or a search-result summary only.

---

## 1. Vector storage and search

### 1.1 Local measurement: brute force at 512-d [measured]

Script: throwaway benchmark (`/tmp/tl_bench/bench.py`, not part of the repo). Random unit vectors, 512-d, single
query, exact top-200 via `X @ q` + `argpartition`. Median of 7 warm runs.

| N frames  | float32 matmul + top-200 | float32 RAM | float16 on disk | int8   | 1-bit  | float16 -> float32 load |
|-----------|--------------------------|-------------|-----------------|--------|--------|-------------------------|
| 10,000    | 0.38 ms                  | 19.5 MiB    | 9.8 MiB         | 4.9 MiB| 0.6 MiB| 0.8 ms                  |
| 100,000   | 5.4 ms                   | 195 MiB     | 97.7 MiB        | 49 MiB | 6.1 MiB| 24 ms                   |
| 1,000,000 | 66.7 ms                  | 1953 MiB    | 977 MiB         | 488 MiB| 61 MiB | 214 ms                  |

Other observations from the same run:
- float16 storage loses nothing that matters: top-10 from float16-roundtripped vectors matched float32 top-10
  exactly (recall@10 = 1.0) at all three sizes.
- Do NOT matmul in float16 directly: numpy has no BLAS path for float16. `X16 @ q16` took 9.5 ms at 10^4 and 96 ms
  at 10^5 (about 18-25x slower than float32). Store float16, compute float32.
- Hamming scan over 1-bit codes (`np.bitwise_count` on uint64 words): 0.1 / 2.0 / 20 ms at 10^4 / 10^5 / 10^6.
- Binary-quantization recall in this run (0.2-0.5 recall@10 with 100-candidate rescore) is NOT representative:
  random Gaussian vectors are the worst case for sign quantization. It only shows the scan cost. Real recall has
  to be measured on actual MobileCLIP2 embeddings before relying on it.
- Caveat: these are scan times only. They exclude the text-encoder forward pass for the query, which will dominate
  end-to-end latency at small N.

Conclusion: exact brute force is comfortably interactive through 10^6 x 512 on this laptop (<70 ms). The limit is
RAM (about 2 GB float32 at 10^6), not latency.

### 1.2 The draft's actual scaling problem is cache invalidation, not search

`Store.matrix()` in `timelens/store.py` rebuilds the whole matrix (`SELECT id, embedding FROM frames` + `np.stack`
of per-row `np.frombuffer`) whenever `_version` changes, and `add_frame` bumps `_version` on every frame. While a
video is playing (one frame every 2-5 s) every search therefore reloads every embedding from SQLite. That is O(N)
Python-level work per search. Measured with the draft's exact load path on a temp database (warm page cache):
19.8 ms at 10^4 rows and 241 ms at 10^5 rows, so roughly 2.4 s at 10^6 (extrapolated). That is about 45x the cost
of the scan it precedes. `matrix()` also holds the store lock for the whole reload, which stalls ingest. Fix: keep
a growable in-memory array and append on insert; on delete, drop rows with a boolean mask (or tombstone + periodic
compaction). Rebuild from SQLite only at startup (one `b"".join` + `np.frombuffer` over all BLOBs took 154 ms at
10^5 rows). [measured]

### 1.3 sqlite-vec status (Dec 2026)

- Latest stable is v0.1.9 (31 Mar 2026); stable releases are still brute-force only. ANN indexes (rescore, DiskANN,
  IVF "experimental, not enabled") exist only in the v0.1.10 alphas; newest is v0.1.10-alpha.4 (18 May; the page
  shows no year, 2026 inferred from the v0.1.9 asset timestamps). No stable release since March. v0.1.7 (17 Mar 2026) added DELETE that actually frees space. [primary]
  https://github.com/asg017/sqlite-vec/releases
- It is still pre-1.0. Recent stable releases were fixes to DELETE on vec0 tables (v0.1.9), which is exactly the
  operation "delete a video and all its data" depends on. [primary, same page]
- Rescore index syntax `indexed by rescore(quantizer=bit|int8, oversample=N)`; author-reported 590 ms -> 101 ms at
  1M x 1024 with recall@10 0.988 for bit rescore. [unverified: from search-result summary of third-party issues]
  https://github.com/basicmachines-co/basic-memory/issues/1996
- Third-party brute-force numbers for stable sqlite-vec vary a lot (under 100 ms at 121k rows in one project,
  3.5 s warm p95 at 100k in another, about 690 ms at 500k in a third). [unverified, secondary; dimensions differ]

Reading: sqlite-vec's stable path is the same algorithm as the numpy matmul (exhaustive scan) but slower than
Accelerate BLAS and with an extension-loading dependency. Its real advantages are transactional consistency with
the rest of the SQLite file and not holding vectors in process RAM. Neither is needed at this scale.

### 1.4 Other engines (why not, at this scale)

| Option | State / fit | Deletion | Verdict for Time Lens |
|---|---|---|---|
| numpy brute force over SQLite BLOBs | Exact; 0.4 / 5 / 67 ms at 10^4 / 10^5 / 10^6 [measured] | Trivial: SQL DELETE + drop rows from the array | Recommended |
| sqlite-vec | Stable 0.1.9 is brute force only; ANN only in 0.1.10 alphas [primary] | DELETE frees space since 0.1.7; DELETE bugs fixed as late as 0.1.9 [primary] | Not needed; revisit if RAM matters |
| hnswlib | Mature HNSW | Tombstones only (`mark_deleted`); space reclaimed only by rebuild; deleted vectors remain readable [secondary, see below] | Poor fit for "really delete a video" |
| FAISS | `IndexFlatIP` is the same brute force; `IndexHNSWFlat.remove_ids` raises "not implemented" [secondary: arXiv 2606.18497] | Flat / IVF / IDMap support removal; HNSW does not | Heavy dependency for no gain |
| usearch | HNSW with removal + compaction (as used by DuckDB VSS) [inferred from duckdb-vss PR #93] | Supported | Unneeded below about 10^6-10^7 |
| DuckDB VSS | HNSW via usearch; delete bugs still being fixed Sep 2026 (PR #93) [primary PR title only]. Persistence of HNSW indexes was behind an "experimental" flag [unverified, from memory] | Via usearch removal | Second database engine for no gain |
| LanceDB / Chroma | Not researched in depth in this pass [unverified]. Both add a second storage engine alongside SQLite and their own compaction story | — | Not justified at 10^4-10^6 |

- "Ghost Vectors: Soft-Deleted Embeddings Remain Reconstructible in HNSW Vector Databases" (arXiv 2606.18497, June
  2026) is directly relevant to the "delete a video and all its data" requirement: tombstone-style deletion in HNSW
  indexes leaves the vector recoverable until a rebuild. With exact brute force over SQLite rows, a delete is a
  real delete (subject to SQLite free-page reuse; see 1.5). [secondary summary; paper not read in full]
  https://arxiv.org/abs/2606.18497
- hnswlib tombstone semantics, `allow_replace_deleted` off by default [secondary]
  https://particula.tech/blog/vector-database-gdpr-erasure-hnsw-soft-delete
- duckdb-vss delete fixes: https://github.com/duckdb/duckdb-vss/pull/93

### 1.5 Recommendation for Q1

1. Keep SQLite as the single source of truth; store embeddings as float16 BLOBs (1,024 bytes per 512-d vector).
2. Keep one contiguous float32 matrix in RAM, appended incrementally (amortised doubling), never rebuilt on write.
3. Search = `X @ q` + `argpartition`. Exact, no recall loss, no index to corrupt or rebuild.
4. Deletes: `DELETE FROM videos` (cascade) + mask rows out of the matrix. Set `PRAGMA secure_delete=ON` if deleted
   content must not linger in free pages, and offer a "compact" action that runs `VACUUM` (WAL file also needs a
   checkpoint). [general SQLite behaviour; not separately verified in this pass]
5. "When does brute force stop being fine?" On this laptop: latency is fine to at least 10^6 (67 ms). RAM is the
   first limit: 2 GB float32 at 10^6. With segment-level storage (section 3) the row count drops by roughly
   10-50x for slide lectures, so 10^6 rows is unlikely to be reached in personal use. If it is: (a) hold float16
   in RAM and convert in chunks, or (b) np.memmap a float32 sidecar file that is a rebuildable cache of the SQLite
   BLOBs, or (c) int8 scalar quantisation (488 MiB at 10^6). Only beyond about 5x10^6 rows is an ANN index worth
   its complexity.
6. Is "SQLite + memory-mapped matrix" the simplest robust option? SQLite + in-RAM matrix is simpler and enough.
   A memmap sidecar is an optimisation for startup time and RAM, at the cost of a second file that must be kept
   consistent; treat it as a cache that is rebuilt if its row count or checksum disagrees with SQLite.

---

## 2. Hybrid retrieval fusion

### 2.1 Evidence

- Bruch, Gai, Ingber, "An Analysis of Fusion Functions for Hybrid Retrieval" (ACM TOIS 2023, arXiv 2210.11934):
  convex combination (CC) of normalised lexical + semantic scores outperforms RRF in-domain and out-of-domain; RRF
  is sensitive to its parameters (contrary to folklore); the choice of normaliser matters little; CC has one weight
  and needs few labelled examples to tune. They recommend "TM2C2" = CC with theoretical min-max normalisation.
  [primary abstract/conclusion via search] https://arxiv.org/abs/2210.11934
- Weaviate switched its default from rankedFusion (RRF) to relativeScoreFusion (min-max then weighted sum) in
  v1.24, citing about 6% better recall on its internal benchmark; default alpha 0.75 (vector-leaning). [primary
  blog/docs] https://weaviate.io/blog/hybrid-search-fusion-algorithms
  https://docs.weaviate.io/weaviate/concepts/search/hybrid-search
- Elasticsearch: RRF retriever (rank_constant 60) GA in 8.16; linear retriever with minmax / l2_norm normalisers
  from 8.18 / 9.0. [secondary] https://bigdataboutique.com/blog/hybrid-search-fusion-methods-compared
- "The Fusion Tax: A Diagnostic Analysis of When Hybrid Retrieval Hurts" (Chauhan and Agarwal, arXiv 2610.30612,
  22 Oct 2026; 7 BEIR datasets, BM25 + 5 dense encoders + SPLADE, 3 fusion functions). Even the best method
  (dense-weighted score interpolation) ranks the relevant document below the better of its two components on
  13-48% of queries and below dense-only on 8-21%, although it wins in aggregate. RRF does worse than score
  interpolation wherever the dense retriever is clearly stronger; the damage is concentrated on queries that only
  one retriever covers. Recommendations: treat "do not fuse" as a valid outcome; prefer score interpolation over RRF
  when one side is clearly stronger. [paraphrased from the arXiv abstract page; preprint, peer-review status
  unknown]
  https://arxiv.org/abs/2610.30612
- This is precisely Time Lens's situation: "the slide with the tree diagram" is covered only by the visual
  retriever (OCR text has no "tree diagram"), and "gradient descent" is covered mainly by OCR. Unweighted RRF
  gives a rank-1 hit from the irrelevant list the same contribution (1/61) as a rank-1 hit from the relevant one.
- Slide retrieval specifically: "What's the Best Way to Retrieve Slides?" (Giouroukis et al., arXiv 2509.15211,
  Sep 2025) compares visual late-interaction models (ColPali-style), visual rerankers, hybrid dense + BM25 with
  RRF, and a VLM-captioning pipeline, on SlideVQA and LPM. Abstract-level finding: captioning needs much less
  embedding storage than late-interaction with comparable retrieval quality. Per-method numbers were not in the
  abstract. [primary abstract only] https://arxiv.org/abs/2509.15211

### 2.2 Structural problem with fusing these two lists

- A frame with no OCR text is absent from the FTS list; a frame can be in the visual list at any rank. RRF handles
  absence gracefully (contributes 0), which is its main practical advantage here.
- CLIP cosine scores for text-to-image are compressed into a narrow band (typically about 0.15-0.35 for
  CLIP-family models) and their absolute level shifts per query. [unverified, general experience; measure on
  MobileCLIP2] Per-query min-max over the top-k stretches noise to [0,1] when nothing is relevant. Per-query
  z-score against the whole corpus (mean/std of `X @ q` over all rows, which brute force gives for free) is a
  better-behaved normaliser and doubles as a "is anything actually similar?" signal for negative queries.
- BM25 from FTS5 is unbounded and "better matches are assigned numerically lower values" (multiplied by -1);
  constants k1 = 1.2, b = 0.75 are hard-coded. [primary] https://sqlite.org/fts5.html

### 2.3 Recommendation for Q2 (fusion)

- Ship weighted RRF first (no labels needed), with weights chosen by a cheap query-type gate (2.4). Keep k = 60;
  with only two lists and a few hundred candidates the exact k matters less than the weights.
- Once the labelled query set exists (section 6), compare against convex combination
  `score = a * z_visual + (1 - a) * norm_bm25` with a single weight a tuned on a dev split, per Bruch et al. Report
  both in the write-up. Do not claim CC is better here without the measurement: both the 2023 and 2026 papers are
  text-to-text BEIR results, not image + OCR.
- Operate fusion on segments, not frames (section 3), so that a slide shown for 3 minutes does not occupy 60 slots.

### 2.4 Query-type handling (visual vs textual) without a classifier

No source found gives a validated router for image + OCR search, and the Fusion Tax paper reports that fusion
failure is only weakly predictable and does not transfer across corpora. So keep this to cheap, inspectable signals
and validate on the labelled set. Proposed signals, all computable in under a millisecond:

1. Strip meta words before either retriever sees the query: `slide, frame, moment, part, scene, video, lecture,
   where, when, show(s/ing/ed), see/saw, talk(s/ed) about, he, she, they, the one with`. These describe the search
   act, not the content. (They are also poor FTS terms: "slide" rarely appears on a slide.)
2. Lexical coverage: look each remaining content term up in the `fts5vocab` table (document frequency). Coverage =
   IDF-weighted fraction of content terms that exist in the OCR vocabulary (after fuzzy expansion, 2.5).
   High coverage -> text-leaning weights. Zero coverage -> visual only (do not run fusion at all).
3. Visual-descriptor lexicon: `diagram, graph, chart, plot, picture, photo, drawing, sketch, figure, table, arrow,
   tree, map, screenshot, handwritten, whiteboard, colour words, shape words`. Any hit -> visual-leaning weights,
   and those words are dropped from the mandatory FTS terms (kept only as optional OR terms).
4. Quoted phrase in the query (`"master theorem"`) -> phrase match required; text weight dominant.
5. Post-retrieval agreement: if the FTS top hit matches all content terms and its visual z-score is also high,
   boost; this is what fusion already rewards.

Weights (starting points, to be tuned on the dev split): default (w_vis, w_txt) = (1.0, 1.0); visual-leaning
(1.0, 0.3); text-leaning (0.6, 1.0). Show a small badge per result ("text match: 'recurrence'" with the FTS
snippet, or "visual match") so the user can see why a result appeared and reformulate. Interaction-log analysis of
the Video Browser Showdown found that participants overwhelmingly reformulate text queries repeatedly against
CLIP-style models and scan result lists, so fast reformulation and legible results matter as much as rank-1
accuracy. [secondary summary of https://doi.org/10.1145/3805622.3810635]

### 2.5 OCR noise and FTS tokenisation [measured locally unless marked]

Local probe: Python 3.12.2, bundled SQLite 3.46.0; trigram tokenizer and `contentless_delete` both available.
Five synthetic OCR lines including `merge_sort(arr, lo, hi)`, `T(n) = 2T(n/2) + O(n)`, and a deliberately
corrupted "recurence relatlon for mergesort".

| Query | porter unicode61 (draft) | trigram | unicode61 tokenchars '_' |
|---|---|---|---|
| `merge sort` | hits `merge_sort(...)`; misses "mergesort" | hits both | hits neither |
| `merge_sort` | hit | hit | hit |
| `mergesort` | hits only "mergesort" | same | same |
| `recurrence` (index has "recurence") | miss | miss | miss |
| `descnt` (index has "descent") | miss | miss | miss |
| `T(n)` unquoted | FTS5 syntax error | syntax error | syntax error |
| `"T(n)"` quoted | hit (phrase `t n`) | hit | hit |

Findings:
- Keep the default unicode61 separators. Splitting `merge_sort` into `merge` + `sort` is what makes the natural
  query "merge sort" find code. Adding `_` to `tokenchars` makes that query fail. camelCase is not split by any
  built-in tokenizer (`mergeSort` -> `mergesort`), so split camelCase and letter/digit boundaries in Python before
  inserting into FTS (index the original text plus the split variants).
- The trigram tokenizer is substring search, not fuzzy search. It rescued the compound word ("merge sort" ->
  "mergesort") but did nothing for OCR misspellings. It also requires query terms of at least 3 characters and
  cannot stem. [primary for the 3-char rule: https://sqlite.org/fts5.html]
- OCR misspellings need query-side fuzzy expansion: for each content term, find vocabulary terms (from `fts5vocab`)
  within edit distance 1 (length 5-8) or 2 (length 9+), OR them into the MATCH expression. The vocabulary is small
  (tens of thousands of terms at most), so a brute-force scan per query term is milliseconds. This also catches
  the common OCR confusions (l/I/1, O/0, rn/m). [design inference; not benchmarked]
- User text must never be passed to MATCH raw. Unquoted `T(n)` is a syntax error, and the draft's
  `except sqlite3.OperationalError: return []` turns that into "no text hits" silently. Build the MATCH string
  from individually double-quoted tokens (`"t" "n"`), joined with OR, and log errors.
- Use an OR query ranked by bm25, not AND. bm25 already rewards more matching and rarer terms; AND fails as soon
  as one term was misread by OCR. FTS5 bm25 constants are fixed at k1 = 1.2, b = 0.75. [primary]
- The draft's `frames_fts` is a normal FTS5 table, so OCR text is stored twice (once in `frames.ocr_text`, once in
  the FTS content table). An external-content table (`content='segments', content_rowid='id'`) with three
  triggers removes the duplicate. Verified locally: `ON DELETE CASCADE` from `videos` fires the AFTER DELETE
  trigger, the FTS `integrity-check` passes afterwards, and `snippet()` still works.
- Porter stemming is English-only [primary]. `remove_diacritics 2` is the more complete setting; the default is 1.
  [primary]
- `detail=column` or `detail=none` shrink the FTS index a lot (sqlite.org example: 743 MiB full -> 340 MiB column
  -> 134 MiB none on a 1,636 MiB corpus) but disable phrase queries, which quoted queries and `"T(n)"` need. Keep
  `detail=full`; OCR text is small after segment dedup. [primary]

### 2.6 Prompt templates for the CLIP text side

- CLIP paper (Radford et al., arXiv 2103.00020): "A photo of a {label}." gives +1.3 points over bare labels on
  ImageNet; ensembling 80 templates gives "an additional 3.5% over the single default prompt"; combined almost 5
  points. These are zero-shot classification numbers. [primary, via search summary]
  https://arxiv.org/abs/2103.00020
- Evidence for retrieval with free-form queries is thin and mixed: one study of short-query image retrieval found
  no gain from template wrapping (AICS 2024, https://ceur-ws.org/Vol-3910/aics2024_p46.pdf) and a domain
  generalisation paper measured only +0.5 from the 80-template ensemble (arXiv 2309.12530). [secondary, snippets]
- Recommendation: treat it as an ablation, not an assumption. Candidate: embed three strings and average the
  normalised embeddings, then renormalise: the cleaned query, `a lecture slide showing {q}`, and
  `a screenshot of a video lecture about {q}`. Cost is three text-encoder passes per query (batch them; cache
  query embeddings in an LRU). Keep whichever variant wins on the dev split.
- Strip the meta words (2.4 item 1) before templating so the template supplies the context once. Do not strip
  ordinary stopwords for the CLIP side: CLIP-style text encoders are trained on natural captions and word order
  and function words carry meaning ("tree with arrows" vs "arrows"). [reasoning, unverified]
- Subtract-the-mean ("centering") of text embeddings was the largest lever in one 2026 remote-sensing zero-shot
  study (over +19%, arXiv 2606.20702). Different domain and task; cheap to try as an ablation. The corpus z-score
  normalisation proposed in 2.2 addresses a related problem (per-query score offset). [secondary, snippet only]

---

## 3. Frame sampling, dedup, and the segment representation

### 3.1 Evidence

- SliTraNet (Sindel et al., arXiv 2202.03540; read in full). Test set: 14 lecture videos, 190 minutes, 380
  slide transitions, 25 fps, lectures containing slides, speaker views and inserted clips. Table I:

  | Method | Precision | Recall | F1 |
  |---|---|---|---|
  | Frame difference, blurred grayscale (Perelman-style) | 36.10 | 96.05 | 52.48 |
  | Frame difference, blurred RGB | 36.79 | 96.05 | 53.21 |
  | 2-D ResNet18 pair classifier (gray) | 38.97 | 93.42 | 55.00 |
  | Blurred difference + 3-D ResNet50 refinement | 82.35 | 95.79 | 88.56 |
  | SliTraNet (full) | 86.76 | 93.16 | 89.85 |

  Takeaways for Time Lens: (a) a trivial blurred-difference detector already finds 96% of slide transitions; its
  weakness is false positives, which the paper attributes to video segments (speaker view, inserted clips) "where
  short static sequences alternate with motions". For an index, a false positive costs one extra row; a miss
  loses a slide. So the cheap detector has the right error profile and the heavy 3-D CNN stage is unnecessary.
  (b) The paper compares each frame to an anchor frame (the first frame of the current static run), not to the
  previous frame; this is what catches gradual changes. (c) Documented failure: animated slides where only thin
  lines are added were missed. (d) Matching tolerance was 20 frames (0.8 s at 25 fps). (e) Full SliTraNet took
  "less than 90 min to process the 190 min test data", so it is not a candidate for on-the-fly use.
  https://arxiv.org/abs/2202.03540
- PySceneDetect: detectors and defaults (0.7.1 docs): ContentDetector threshold 27.0 / min_scene_len 15 frames;
  AdaptiveDetector adaptive_threshold 3.0, window_width 2, min_content_val 15.0; HashDetector threshold 0.395,
  size 16, lowpass 2; HistogramDetector threshold 0.05, bins 256. Newer releases changed hash/histogram defaults
  (0.35 / size 8; 0.20 / 128 bins). [primary docs via search summary]
  https://www.scenedetect.com/docs/latest/api/detectors.html
  It is not directly usable here: it is built to read a video file or stream frame by frame [from memory, not
  re-checked], and Time Lens only ever has sparse samples (0.2-0.5 fps) and must not store video. Its defaults are tuned for cuts between consecutive frames at
  24-30 fps, not for samples 3 s apart. What transfers is the choice of metric (HSV/luma mean difference or
  perceptual-hash distance) and the "minimum scene length" idea.
- Other slide-transition work found but not read: Jeong et al. 2015 (SIFT similarity threshold, Multimedia Tools
  and Applications); Liu et al. 2017/2019 (sparse time-varying graphs; spatio-temporal ResNets); Eruvaram et al.
  2020 "An Experimental Comparative Study on Slide Change Detection in Lecture Videos" (IJIT). [citations from the
  SliTraNet reference list]
- Every comparable capture system dedups on change (section 5): Windrecorder indexes only when content or text
  changes; Recall snapshots on visual change; screenpipe dedups identical frames; OpenRecall compares against the
  prior frame.

### 3.2 Recommendation: segments are the stored unit

Store one row per segment = "this content was visible in this video from t_start to t_end", with one embedding,
one OCR text, one thumbnail. Do not store per-frame rows.

Why:
- Size: thumbnails dominate storage (3.4). Rows drop by roughly the slide dwell time divided by the sampling
  interval. For a slide deck at 1-2 minutes per slide and 3 s sampling that is about 20-40x. [my estimate; dwell
  time is unverified and content-dependent; talking-head video gets little or no reduction]
- Retrieval quality: per-frame rows put dozens of near-identical frames into each ranked list, which wastes the
  top-k window and distorts rank fusion (the 60th copy of a slide has rank 60 for no reason). One row per segment
  makes rank meaningful.
- Seeking: t_start is the first appearance by construction. With per-frame rows plus post-hoc merging, the
  "start" is merely the earliest frame that happened to be retrieved in the top-k.
- Presentation: a span ("12:05-14:10") is available without extra work.

Two-stage dedup:

Stage A, in the extension (saves upload bytes and server work). Draw the frame to a tiny canvas (for example
32x18 grayscale), keep the signature of the last uploaded frame for this video (the anchor), compute mean absolute
difference. If below a conservative threshold, do not upload; send a heartbeat `{video_key, t}` so the server can
extend `t_end`. Compare against the anchor, not the previous sample, so slow accumulation (handwriting, bullets
building) eventually crosses the threshold. Force a full upload at least every 60-120 s of unchanged content as a
safety net. Starting threshold: mean abs diff under 2-3 on a 0-255 scale after downscaling. [unverified starting
point; codec noise on static slides must be measured on real YouTube frames]

Stage B, on the server (after embedding + OCR). Compare the new frame to the open segment's anchor:
- same segment if cosine(embedding, anchor embedding) >= 0.93 AND OCR token Jaccard >= 0.8 (or both frames have
  fewer than 3 OCR tokens). Extend `t_end`, increment `n_samples`. If the new frame's OCR token set is a strict
  superset of the representative's, replace the representative (embedding, OCR, thumbnail) and keep `t_start`.
- otherwise close the segment and open a new one.
The OCR condition is essential. Two different text-heavy slides in the same template are very close in CLIP
space, so an embedding-only rule would merge distinct slides. [reasoning; both thresholds are unverified starting
points to calibrate on 3-5 hand-labelled videos]

Playback realities the segment logic must handle:
- Seeks and rate changes. Segments live in player time. If the gap between consecutive samples in player time is
  not roughly (wall-clock gap x playback rate), a seek happened: close the open segment, never extend across it.
- Re-watching. Before opening a new segment at (video, t), look for an existing segment of that video whose
  [t_start - 5 s, t_end + 5 s] contains t and whose anchor matches; if found, extend it instead (this replaces the
  draft's `has_frame_near(..., tol=1.0)` check).
- Record `t_prev` (the last sample before `t_start`). The real transition lies in (t_prev, t_start].

Seeking: target = max(0, t_start - pre_roll), pre_roll = 5 s by default (one sampling interval of uncertainty plus
a couple of seconds so the speaker's sentence is not cut). When a text match selected the segment because of a
term that the previous segment lacked, t_start is already "the moment it appeared". No source was found that
studies pre-roll length; treat 5 s as a UX default and make it a setting.

### 3.3 Sampling rate

2-5 s is consistent with peers: Windrecorder defaults to 3 s; OpenRecall and Recall capture every few seconds on
change. [secondary] With Stage A in place the sampling interval mostly sets timestamp resolution, not storage, so
2-3 s is affordable. An event-driven trigger is a cheap addition: sample immediately on `seeked` and shortly after
`play`.

### 3.4 Storage arithmetic

Thumbnail sizes for one synthetic 16:9 text slide with a small diagram [measured with Pillow; a synthetic slide is
an optimistic lower bound, real frames with photos or a speaker inset will be larger]:

| Width | JPEG q80 | JPEG q70 | WebP q75 | WebP q60 |
|---|---|---|---|---|
| 480 px | 16.8 KB | 14.2 KB | 9.9 KB | 9.0 KB |
| 384 px | 12.4 KB | 10.3 KB | 7.2 KB | 6.3 KB |
| 320 px | 9.3 KB | 7.8 KB | 5.3 KB | 4.8 KB |

Per stored unit: embedding 1.0 KB (512 x float16) + OCR text and FTS index roughly 1-3 KB [estimate] + thumbnail
10-40 KB. Thumbnails are 80-90% of the footprint, so thumbnail format and row count are the only levers that
matter for "stay small". Embedding quantisation is irrelevant by comparison.

| Design | Rows per hour of video | Approx. storage per hour |
|---|---|---|
| Draft: per-frame, 1 frame / 3 s, 480 px JPEG | 1,200 | about 25-50 MB |
| Segments, slide lecture (30-120 segments/h), 480 px WebP | 30-120 | about 0.5-3 MB |

[estimates derived from the table above; must be replaced by measured numbers]
For scale: screenpipe reports about 300 MB of JPEGs per 8-hour day in its event-driven mode and 5-10 GB/month in
its docs; Windrecorder 2-100 MB per hour of screen video; Recall budgets 25 GB for about 3 months. [secondary]

---

## 4. Merging nearby hits

### 4.1 What the moment-retrieval literature does

- TVR / video corpus moment retrieval (Lei et al., ECCV 2020): metric is R@K (K = 1, 5, 10, 100) at temporal IoU
  0.5 and 0.7; a prediction counts only if it is in the right video and overlaps enough. The arXiv v1 baselines
  used temporal NMS at IoU 0.5; the published version dropped NMS because it gave no reliable validation gain.
  [primary paper via search summary] https://arxiv.org/abs/2001.09099
- Later VCMR systems still apply NMS as the last step: DiTraR (arXiv 2611.27931, Nov 2026) uses temporal NMS at
  IoU 0.7 and returns 100 moments; EventFormer (arXiv 2402.13566) applies NMS after a top-10 video stage.
  [secondary snippets]
- QVHighlights / Moment-DETR: R1@0.5, R1@0.7, mAP@0.5, mAP@0.75, average mAP over 0.5:0.05:0.95. [primary via
  search summary] https://arxiv.org/abs/2107.09609
- Typical annotated moment lengths are on the order of 10-25 s in these datasets. [from memory, unverified] That
  is the same order as the draft's 20 s window, but those datasets are TV and vlog content, not slide lectures
  where the natural unit is a slide's dwell time.

No source found prescribes a window for point-hit merging in lecture search; the numbers below are design defaults.

### 4.2 Critique of "greedy merge within +/-20 s"

- If the merge is transitive (hit A within 20 s of B, B within 20 s of C, ...), a lecture where many frames match
  weakly chains into one multi-minute result. NMS semantics (suppress around the best hit) do not chain.
- A fixed window ignores content boundaries: it merges two different slides 15 s apart and splits one slide shown
  for 3 minutes into several results.
- The earliest retrieved frame is not the first appearance of the content (top-k truncation).

### 4.3 Recommendation

With segments, most of the merging problem disappears: a slide is already one row with a span. What remains is
grouping adjacent segments that all match (a build sequence, a whiteboard filling up).

Algorithm (per query, after fusion, over the top ~100 segments):
1. Sort candidates by fused score. Take the best unassigned segment as a group seed (peak).
2. Extend the group left and right through candidate segments of the same video while (a) the gap between
   segments is <= 10 s, (b) the neighbour's score is >= 0.6 x the peak score, and (c) the group span stays
   <= 180 s. Mark them assigned. This is 1-D NMS with a score floor; it cannot chain through weak matches.
3. Group score = peak score (max). Do not sum: sums favour long, densely sampled stretches.
4. Result = {video, span [min t_start, max t_end], seek target = peak segment's t_start - pre_roll, peak
   thumbnail, up to 3 further thumbnails, matched-text snippet}.
5. Diversity: at most 3 groups per video in the top 10, so one long lecture cannot fill the page, while distinct
   moments of the same video can still both appear.
All constants (10 s, 0.6, 180 s, 3) are unverified defaults; tune on the dev split.

Presentation: show "12:05-14:10 (seen for 2 min)" with the seek link at the peak segment. Seeking to the group
start is wrong when the best match is the last build step; seeking to the peak segment's start is the safer
default, with the earlier segments available as a thumbnail strip.

---

## 5. Comparable local "recall" systems, and localhost security

### 5.1 How peers do it

| System | Capture | Dedup | Text source / OCR | Storage | Embeddings | Storage rate |
|---|---|---|---|---|---|---|
| screenpipe (current) | Event-driven (app switch, click, typing pause, scroll, clipboard); older design polled at about 1 fps (0.5 on macOS) | Identical frames dropped; per-window hash cache; black frames skipped | Accessibility tree first; OCR fallback: Apple Vision (macOS), Windows OCR, Tesseract (Linux) | SQLite (WAL) + FTS5; JPEG files in a data dir | Not the primary path | Docs: 5-10 GB/month; README: about 20 GB/month; about 300 MB JPEG per 8 h day |
| Microsoft Recall | "Every few seconds", triggered by visual change | Change-triggered | OCR at capture time | Encrypted DB + per-snapshot encryption (after redesign) | Yes: "semantic index" over image and text, keys held in a VBS enclave | 25 GB default budget for about 3 months |
| Windrecorder | Every 3 s by default; alt. 15-minute ffmpeg segments | Indexes only on content/text change | OCR, run during idle time | One SQLite DB per month + compressed video | Optional image description | 10-20 GB/month video + about 160 MB SQLite; 2-100 MB/h |
| OpenRecall | Interval screenshots (value not confirmed) | Compare with previous frame + user-activity check | python-doctr | SQLite (`recall.db`) + WebP files; embeddings as BLOBs in SQLite | sentence-transformers over OCR text | not found |
| Rewind (defunct) | Continuous | Frame differencing [low-authority source] | OCR + macOS APIs | Local | not found | Vendor claim "up to 3,750x" compression (10.5 GB -> 2.8 MB); about 14 GB/month in third-party listings |

Sources: https://docs.screenpipe.com/architecture , https://screenpipe.com/security/architecture ,
https://blogs.windows.com/windowsexperience/2024/09/27/update-on-recall-security-and-privacy-architecture/ ,
https://github.com/yuka-friends/Windrecorder , https://deepwiki.com/openrecall/openrecall .
All rows are from search-result summaries of these pages [secondary]; screenpipe's storage figures disagree with
each other across its own docs and README. Rewind figures are vendor marketing or low-authority sites; Rewind was
reportedly shut down in December 2025 after Meta acquired Limitless [low-authority sources, unverified].

Lessons that transfer:
1. Everyone uses SQLite + FTS over OCR text as the primary index, with embeddings stored as BLOBs next to it
   (OpenRecall does exactly the draft's "BLOBs in SQLite" approach). The draft is mainstream.
2. Everyone dedups at capture time on change. The draft's per-frame storage is the outlier.
3. Time Lens stores thumbnails only, so its per-hour footprint should be one to two orders of magnitude below
   the screen recorders. That is a claim worth measuring and reporting.
4. Security lesson from Recall: the May-June 2024 preview kept an unencrypted SQLite database in a user-readable
   folder, so any process running as the user (an infostealer) could take the whole history; Microsoft redesigned
   around a VBS enclave, per-snapshot encryption and Windows Hello, made it opt-in, and shipped in April 2025.
   A residual plaintext rendering path (AIXHost.exe) was still criticised. [secondary; primary is the Microsoft
   post above] Time Lens cannot match enclave isolation. Be honest about the threat model: the index is as
   private as the user's home directory. Mitigations within reach: `~/.timelens` mode 0700 and files 0600, a
   site allowlist (capture only on sites the user opted in to), a visible pause toggle, no capture in incognito,
   per-video delete that really deletes, and a "delete everything" button.

### 5.2 Localhost service security

Threat: any web page the user visits can make the browser send requests to `http://127.0.0.1:8765`. Binding to
loopback only stops other machines, not the user's own browser.

Layered defences, in order of importance:
1. Bind 127.0.0.1 only (the draft does; keep `TIMELENS_HOST` from being set to 0.0.0.0 without a loud warning).
2. Host header allowlist, to stop DNS rebinding. In a rebinding attack the page's origin is `attacker.example`
   re-pointed at 127.0.0.1, so the request is same-origin from the browser's view and CORS does not apply, but the
   Host header still says `attacker.example:8765`. Scripts cannot set Host (forbidden header). Apply to every
   method and path. Starlette's `TrustedHostMiddleware(allowed_hosts=["127.0.0.1", "localhost"])` does this:
   verified against the installed Starlette 1.10.0 with a test client: `Host: 127.0.0.1:8765` and
   `localhost:8765` return 200; `attacker.example:8765` and `127.0.0.1.attacker.example:8765` return
   400 "Invalid host header". [measured]
   Background: https://github.blog/security/application-security/dns-rebinding-attacks-explained-the-lookup-is-coming-from-inside-the-house/
   and https://docs.gofiber.io/blog/fiber-v3-dns-rebinding-host-authorization/
3. Shared-secret token on every endpoint, sent as `Authorization: Bearer <token>`. Generate 32 random bytes on
   first run, store in `~/.timelens/token` (0600), pair with the extension once (paste into options, stored in
   `chrome.storage.local`), compare with `hmac.compare_digest`. A custom header also forces a CORS preflight on
   any cross-origin page, so blind "simple" POSTs from a web page cannot reach the handler. Never put the token in
   a URL.
4. Origin check server-side: if an `Origin` header is present it must equal `chrome-extension://<extension id>`;
   reject anything else. Do not treat a missing Origin as trusted on its own (one project's middleware made that
   mistake, see https://github.com/burakdede/lorepack/issues/547 ); the token covers that case. Compare against a
   fixed allowlist, never against the Host header (a rebinding page passes a Host == Origin test).
5. CORS: `allow_origins=["chrome-extension://<id>"]`, no wildcard, no credentials. CORS only controls who may
   read responses; it is not access control for writes, which is why 3 and 4 exist.
6. Chrome's Local Network Access permission (prompt launched in Chrome 142; replaces the paused Private Network
   Access preflights) makes public pages ask the user before they can reach loopback addresses, including
   127.0.0.0/8. Useful second layer, but it does not cover other browsers, older versions, or prompts the user
   accepts. [primary] https://developer.chrome.com/blog/local-network-access
7. Extension side: do all network calls from the service worker (or an offscreen document), never from content
   scripts. Chrome docs: service workers and extension pages can reach hosts listed in `host_permissions`;
   "Cross-origin requests are always treated as such in content scripts, even if the extension has host
   permissions". Content scripts should pass frame data by message, and the worker should build the URL itself:
   "A malicious web page may be able to forge such messages". Request only
   `http://127.0.0.1:8765/*` as a host permission. [primary; the two quotations are as returned by the page
   fetch, re-check wording before quoting them elsewhere]
   https://developer.chrome.com/docs/extensions/develop/concepts/network-requests
8. Hygiene: disable `/docs` and `/openapi.json`; cap request body size (about 1 MB per frame); validate
   content type; serve thumbnails through the same token check (fetch as blob in the extension page instead of a
   bare `<img src>`), with `Cache-Control: private`.

Unverified points to test on current Chrome before relying on them:
- Whether Local Network Access applies to extension service-worker fetches at all (the LNA post does not mention
  extensions).
- The exact Origin header an extension service-worker fetch carries (expected `chrome-extension://<id>`; the
  network-requests doc does not state it). The extension ID of an unpacked extension changes with its path unless
  a `key` is pinned in the manifest [from memory, unverified], which matters for items 4 and 5.

---

## 6. Evaluation

### 6.1 What exists to borrow from

- No lecture-specific moment-retrieval benchmark turned up in this pass. What exists is slide-level:
  LPM (Lee et al., ICCV 2023; 9,031 slides, 334 videos, 187 hours, 35 courses; tasks are figure-to-text and
  text-to-figure retrieval and slide-explanation generation; https://github.com/dondongwon/LPMDataset ), SlideVQA,
  LecSD (50,000 annotated slides, natural-language or sketch queries; arXiv 2506.23605), and LVVO (object
  detection on 4,000 lecture frames; arXiv 2506.13657). M3AV and LectureBank were not verified in this pass.
  [secondary summaries] LPM's text-to-figure task could serve as an optional external sanity check of the visual
  retriever, but it does not test timestamps.
- Methodology to borrow:
  - TVR video-corpus moment retrieval: a hit needs the right video and the right time; report R@K at fixed
    temporal thresholds. https://arxiv.org/abs/2001.09099
  - Known-item search from the Video Browser Showdown and Lifelog Search Challenge: a person describes a scene
    they remember; success is finding any frame of the target segment. An offline evaluation in that tradition
    used just 17 textual known-item queries and reported Recall@1 and Recall@10, counting a multi-shot target by
    its best-ranked shot (arXiv 2505.15128). That is precedent for a small, carefully built query set and for
    "any hit inside the target span counts". [secondary summaries] https://arxiv.org/abs/2502.15683
  - The Fusion Tax paper's per-query view: report how often fusion ranks the target below the better single
    retriever, not only the aggregate. https://arxiv.org/abs/2610.30612

### 6.2 Protocol

Corpus: index 20-40 real lecture videos you have watched (slides, code, whiteboard, talking head), plus
distractors. Recall@1 is easy on a 20-video index, so always report index size (videos, segments), and add
distractor lectures until the index is at least a few thousand segments.

Queries: 60-100 answerable + 15-20 unanswerable.
- Label each as: query text, video, ground-truth span [gt_start, gt_end], type.
- Stratify by type and report per type: visual-only (diagram, figure, photo), on-screen text (term is literally
  on screen), paraphrase (concept, different words from the slide), code/math, handwriting/whiteboard.
- Write queries from memory before looking at the frame, or have a second person write some. Queries typed while
  looking at the slide copy its words and inflate the OCR path.
- Split once into dev (about 40%) and test (about 60%). Tune every threshold and weight on dev only. Freeze,
  then run test once.

Metrics:
- Hit@K for K = 1, 3, 5: a result is correct if it is the right video and its seek target lies in
  [gt_start - 10 s, gt_end]. This matches what the product does (jump to a point).
- MRR over answerable queries.
- Timestamp error: median and 90th percentile of |seek target - gt_start| over hits; also Hit@1 at tolerances of
  5, 10 and 30 s to show the curve.
- Secondary, stricter: span IoU >= 0.5 between the returned span and the ground truth (TVR-style).
- Negative queries: false-positive rate at the chosen "no confident result" threshold, plus AUROC of the top
  score for answerable vs unanswerable queries.
- With 60 queries a 70% Hit@1 has a 95% interval of roughly +/-12 points. Report bootstrap confidence intervals
  and do not claim differences smaller than that.

Ablations (same queries): visual only; OCR only; RRF; weighted RRF with the query gate; convex combination;
per-frame rows vs segments; with and without prompt templates; with and without fuzzy expansion. Report the
"fusion tax": the fraction of queries where the fused rank is worse than the better single retriever.

Systems numbers:
- Warm search latency, p50 and p95 over at least 200 runs, broken down: text encode, matrix scan, FTS, fuse and
  merge. Report cold start separately (model load + matrix load).
- Indexing cost: ms per uploaded frame (embed, OCR, write), and CPU/GPU seconds per minute of video at the chosen
  sampling rate; fraction of samples dropped by Stage A and merged by Stage B.
- Storage: bytes per hour of video, split into thumbnails / embeddings / OCR + FTS / SQLite overhead.
- Upload volume: bytes per minute of playback sent to the service.
- Segment detection: label slide changes in 3-5 videos; precision and recall with a tolerance of one sampling
  interval (SliTraNet used 20 frames, 0.8 s, at full frame rate).

Honesty notes for a portfolio: state that queries and labels are by one person, that the corpus is personal and
small, which numbers were tuned on dev, and show failure cases.

---

## 7. Critique of the current draft (summary)

Works as is: SQLite + WAL, float16 BLOBs, in-memory exact cosine, FTS5 bm25, RRF, thumbnails only. This is the
same shape as OpenRecall and close to screenpipe, and exact search is fast enough to 10^6 rows.

Problems, most important first:
1. Per-frame rows. Storage is dominated by thumbnails, so this is a 10-50x storage cost on slide content, and it
   degrades rank fusion and seek accuracy. Move to segments.
2. Matrix cache invalidated on every insert (`_version += 1` in `add_frame`); each search during playback
   reloads all embeddings from SQLite. Append incrementally.
3. One SQLite connection shared across threads. This is memory-safe (`sqlite3.threadsafety == 3`, serialized,
   in this build) and all writes take the store lock, but reads (`text_search`, `frames_by_ids`, `list_videos`)
   run without the lock on the same connection, so they are not isolated from a write transaction in progress
   (for example a frame row whose FTS row is not inserted yet), and WAL's reader snapshots are not used at all.
   Use one writer connection behind the lock and a separate read connection per thread. Every connection must set
   `PRAGMA foreign_keys=ON` (it is per-connection), or cascade deletes silently do not happen on it.
4. Unweighted RRF treats a noise list as equal to a signal list on single-modality queries. Gate or weight.
5. FTS query errors are swallowed (returns []), and raw user text can be a syntax error. Quote tokens.
6. OCR text stored twice (regular FTS5 table). Use external content + triggers.
7. `delete_video` removes DB rows then files without a recovery path: a crash in between orphans thumbnails. Add
   a startup sweep for thumbnail directories with no matching video, and set `secure_delete`.
8. "+/-20 s greedy merge" can chain and ignores slide boundaries (4.2).
9. No "no confident result" behaviour: brute-force cosine always returns a top-k, even for content never watched.
10. No fuzzy matching for OCR errors; porter stemming does not help there.

---

## Recommended design

### Storage

- One SQLite file `index.sqlite3`: WAL, `synchronous=NORMAL`, `foreign_keys=ON`, `secure_delete=ON`.
- Thumbnails: 480 px wide WebP at quality about 70-75 (Pillow in this venv has WebP and AVIF). Either files under
  `thumbs/<video_id>/<segment_id>.webp` as now, or BLOBs in a second SQLite file `thumbs.sqlite3`. sqlite.org
  reports small blobs read faster from SQLite than from individual files and take less disk
  (https://sqlite.org/fasterthanfs.html) [from memory, not re-read in this pass]. Files are fine at this scale;
  the BLOB variant makes video deletion a single transaction.
- Embeddings: float16 little-endian BLOB, L2-normalised before the cast, keyed by (segment, model).

Schema sketch:

```sql
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);           -- schema_version, active_model, dim
CREATE TABLE videos (
  id INTEGER PRIMARY KEY,
  video_key TEXT UNIQUE NOT NULL,      -- yt:<id> or url:<canonical>
  site TEXT NOT NULL, url TEXT NOT NULL, title TEXT NOT NULL,
  duration REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE segments (
  id INTEGER PRIMARY KEY,
  video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_start REAL NOT NULL,               -- player time of first sample showing this content
  t_end   REAL NOT NULL,               -- player time of last sample still matching
  t_prev  REAL,                        -- last sample before t_start; transition is in (t_prev, t_start]
  n_samples INTEGER NOT NULL DEFAULT 1,
  first_seen_at REAL NOT NULL, last_seen_at REAL NOT NULL,      -- wall clock
  sig BLOB,                            -- small grayscale signature / dHash of the anchor frame
  ocr_text TEXT NOT NULL DEFAULT '',   -- representative OCR, with camelCase/digit splits appended
  ocr_ntok INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX segments_video_t ON segments(video_id, t_start);
CREATE TABLE embeddings (
  segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  model TEXT NOT NULL,
  vec BLOB NOT NULL,                   -- float16, L2-normalised
  PRIMARY KEY (segment_id, model)
) WITHOUT ROWID;
CREATE VIRTUAL TABLE segments_fts USING fts5(
  ocr_text, content='segments', content_rowid='id',
  tokenize='porter unicode61 remove_diacritics 2'
);
CREATE TRIGGER segments_ai AFTER INSERT ON segments BEGIN
  INSERT INTO segments_fts(rowid, ocr_text) VALUES (new.id, new.ocr_text); END;
CREATE TRIGGER segments_ad AFTER DELETE ON segments BEGIN
  INSERT INTO segments_fts(segments_fts, rowid, ocr_text) VALUES ('delete', old.id, old.ocr_text); END;
CREATE TRIGGER segments_au AFTER UPDATE OF ocr_text ON segments BEGIN
  INSERT INTO segments_fts(segments_fts, rowid, ocr_text) VALUES ('delete', old.id, old.ocr_text);
  INSERT INTO segments_fts(rowid, ocr_text) VALUES (new.id, new.ocr_text); END;
CREATE VIRTUAL TABLE segments_vocab USING fts5vocab(segments_fts, 'row');   -- term, doc, cnt
CREATE VIRTUAL TABLE videos_fts USING fts5(title, content='videos', content_rowid='id');  -- optional title prior
```

(The trigger + cascade + snippet combination was run locally on SQLite 3.46.0 and passed the FTS5
integrity-check.)

### Vector search

- In-RAM float32 matrix + parallel `segment_id` and `video_id` arrays, loaded once at startup, appended on insert
  (capacity doubling), rows masked out on delete, compacted when more than about 10% are dead.
- Search: `scores = X[:n] @ q`; corpus mean and std of `scores` for the z-score; `argpartition` for top 200.
- No ANN, no sqlite-vec, no quantisation until measured row count passes about 10^6 or RAM becomes a concern.

### Ingest

- Extension: sample every 3 s while playing, plus on `seeked`. Stage A signature check against the last uploaded
  frame; heartbeat when unchanged; forced upload every 90 s. Upload at up to 1280 px wide so OCR has enough
  resolution; the server keeps only the 480 px thumbnail.
- Server Stage B: same segment if cosine >= 0.93 and OCR Jaccard >= 0.8 against the segment anchor; replace the
  representative when OCR grows to a superset; close segments on seeks; re-attach on re-watch.

### Query pipeline

1. Clean: lower-case, strip meta words; extract quoted phrases; content terms.
2. Text side: fuzzy-expand content terms against `segments_vocab` (edit distance 1 for length 5-8, 2 for 9+);
   MATCH string of quoted tokens joined with OR; top 200 by bm25.
3. Visual side: embed cleaned query (optionally the 3-template average); brute-force top 200; keep z-scores.
4. Gate: choose (w_vis, w_txt) from lexical coverage, visual-descriptor words, quoted phrases (2.4). If the text
   list is empty, skip fusion.
5. Fuse: `score(d) = w_vis / (60 + rank_vis(d)) + w_txt / (60 + rank_txt(d))`, 1-based ranks, absent = 0.
   Alternative to evaluate: `a * clip(z_vis, 0, 6) / 6 + (1 - a) * bm25 / max_bm25`.
6. Group adjacent segments (4.3), cap 3 groups per video in the top 10.
7. Confidence: if there is no text hit and the best visual z-score is below about 3, label the results
   "low confidence" (do not hide them until the threshold has been calibrated on negative queries).
8. Return: title, span, seek URL (`&t=<int seconds>s` for YouTube), thumbnail, snippet, match badge.

### Thresholds (all starting points to tune on the dev split)

| Parameter | Start | Basis |
|---|---|---|
| Sampling interval | 3 s | Windrecorder default; peers "every few seconds" |
| Stage A mean abs diff (32x18 gray, 0-255) | < 2.5 = unchanged | unverified; calibrate against codec noise |
| Forced re-upload when unchanged | 90 s | safety net, unverified |
| Stage B cosine / OCR Jaccard | 0.93 / 0.8 | unverified; calibrate on labelled transitions |
| RRF k | 60 | Cormack et al. convention; Elastic default |
| Candidate depth per list | 200 | enough for grouping; cheap |
| Gate weights (vis, txt) | (1, 1) / (1, 0.3) / (0.6, 1) | unverified |
| Group gap / score floor / max span | 10 s / 0.6 x peak / 180 s | unverified |
| Seek pre-roll | 5 s | one sampling interval + context; unverified |
| Low-confidence visual z | < 3 | unverified |
| Per-video cap in top 10 | 3 | unverified |

### Service security

127.0.0.1 bind; `TrustedHostMiddleware(["127.0.0.1", "localhost"])`; bearer token on all routes; Origin
allowlist of the single extension origin; CORS restricted to it; all extension network calls from the service
worker; docs endpoints off; body size cap; data dir 0700.

### Build order

1. Segments + incremental matrix + external-content FTS (fixes storage and the cache bug).
2. Query sanitising, OR + bm25, fuzzy expansion, weighted RRF with the gate, grouping.
3. Labelled query set and the evaluation harness; then tune thresholds and run the ablations.
4. Stage A in the extension, security middleware, WebP thumbnails.

---

## Risks / unknowns

- All dedup, gating, grouping and confidence thresholds above are untested defaults. None is backed by a source
  for this exact setting. The evaluation set has to exist before they mean anything.
- Segment dedup can lose information: if Stage B wrongly merges two different slides, the second is gone for
  good (no frames are kept). Bias thresholds toward over-segmentation; SliTraNet's results suggest cheap
  detectors err on that side anyway. Animated slides with thin incremental changes are a documented miss case.
- Continuous-change content (whiteboard, live coding, scrolling) may produce either one long segment or a new
  segment every sample. Behaviour there is unknown until measured.
- CLIP-family embeddings may not discriminate between text-heavy slides of the same template; if so, the visual
  path contributes little on slide decks and OCR carries retrieval. MobileCLIP2's behaviour on slides was not
  researched here.
- Fusion evidence (Bruch et al. 2023; Fusion Tax 2026) is from text-to-text BEIR retrieval. Whether weighted RRF
  or convex combination wins for image embeddings + OCR bm25 is an open, measurable question. The Fusion Tax
  paper is a recent preprint.
- Binary-quantisation recall in 1.1 was measured on random vectors and says nothing about real embeddings.
- sqlite-vec facts are from its releases page (stable 0.1.9, ANN only in alphas); the rescore benchmark figures
  are third-party and unverified. DuckDB VSS, LanceDB, Chroma and usearch were only lightly checked.
- Peer-system figures (screenpipe, Windrecorder, OpenRecall, Rewind, Recall) come from search summaries of docs,
  READMEs and blogs; several conflict (screenpipe 5-10 vs 20 vs 30 GB/month). OpenRecall's capture interval and
  dedup threshold were not confirmed. Rewind's shutdown details are from low-authority sites.
- Chrome behaviour not confirmed from primary docs: whether Local Network Access gates extension service-worker
  requests to 127.0.0.1, and the exact Origin header on those requests. Test both on the current Chrome release.
- Dataset facts quoted from memory rather than read here: typical moment lengths in TVR / QVHighlights, the
  sqlite.org small-blob comparison, extension-ID stability without a manifest `key`.
- Storage-per-hour figures are arithmetic from one synthetic thumbnail, not measurements of real lectures.
- Player-time bookkeeping (seeks, rate changes, re-watching, live streams, ads inserted into the player) is a
  correctness risk for segment spans; ad frames in particular need to be excluded at capture time.
- Apple Vision OCR quality on code and math (and whether language correction should be off for code) was not
  researched in this note.

---

## Sources

Primary (read directly or measured):
- Local benchmarks and probes on this machine (numpy brute force; FTS5 tokenizers; cascade + triggers; Pillow
  thumbnail sizes; Starlette TrustedHostMiddleware source).
- sqlite-vec releases: https://github.com/asg017/sqlite-vec/releases
- SQLite FTS5: https://sqlite.org/fts5.html
- SliTraNet: https://arxiv.org/abs/2202.03540
- The Fusion Tax (abstract): https://arxiv.org/abs/2610.30612
- What's the Best Way to Retrieve Slides? (abstract): https://arxiv.org/abs/2509.15211
- Chrome Local Network Access: https://developer.chrome.com/blog/local-network-access
- Chrome extensions, cross-origin network requests:
  https://developer.chrome.com/docs/extensions/develop/concepts/network-requests

Via search summaries (not read in full):
- Bruch, Gai, Ingber, fusion functions: https://arxiv.org/abs/2210.11934
- Weaviate fusion: https://weaviate.io/blog/hybrid-search-fusion-algorithms ,
  https://docs.weaviate.io/weaviate/concepts/search/hybrid-search
- Fusion methods overview (Elastic details): https://bigdataboutique.com/blog/hybrid-search-fusion-methods-compared
- CLIP: https://arxiv.org/abs/2103.00020
- PySceneDetect detectors: https://www.scenedetect.com/docs/latest/api/detectors.html
- TVR: https://arxiv.org/abs/2001.09099 ; QVHighlights: https://arxiv.org/abs/2107.09609 ;
  DiTraR: https://arxiv.org/abs/2611.27931 ; EventFormer: https://arxiv.org/abs/2402.13566
- VBS 2024 results: https://arxiv.org/abs/2502.15683 ; VBS log analysis: https://doi.org/10.1145/3805622.3810635 ;
  relevance feedback for known-item search: https://arxiv.org/abs/2505.15128 ;
  LSC review: https://arxiv.org/abs/2506.06743
- LPM: https://github.com/dondongwon/LPMDataset ; LecSD: https://arxiv.org/abs/2506.23605 ;
  LVVO: https://arxiv.org/abs/2506.13657
- Ghost Vectors (HNSW soft delete): https://arxiv.org/abs/2606.18497 ;
  https://particula.tech/blog/vector-database-gdpr-erasure-hnsw-soft-delete ;
  https://github.com/duckdb/duckdb-vss/pull/93
- screenpipe: https://docs.screenpipe.com/architecture , https://screenpipe.com/security/architecture
- Recall: https://blogs.windows.com/windowsexperience/2024/09/27/update-on-recall-security-and-privacy-architecture/
- Windrecorder: https://github.com/yuka-friends/Windrecorder ; OpenRecall: https://deepwiki.com/openrecall/openrecall
- DNS rebinding: https://github.blog/security/application-security/dns-rebinding-attacks-explained-the-lookup-is-coming-from-inside-the-house/ ,
  https://docs.gofiber.io/blog/fiber-v3-dns-rebinding-host-authorization/ ,
  https://github.com/burakdede/lorepack/issues/547
