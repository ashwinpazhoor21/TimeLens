# Time Lens research 02 — embedding models, runtime, OCR, change detection

Status: COMPLETE (2026-12-01). Research only — nothing in the project was changed; small local read-only checks were run from /tmp. Target machine: M2 Max, 32 GB, macOS 26.3, Python 3.12, torch 2.15, open_clip 4.2.2.

Legend: **[V]** = verified against a primary source fetched today; **[S]** = from a search-result summary / secondary source, not re-read in the primary; **[U]** = unverified / my inference.

## TL;DR

- **Resolution, not width, is what makes CLIP-style encoders work on text-rich frames**: SigLIP B/16 goes 26 -> 45 -> 52 nDCG@5 on document retrieval from 224 -> 384 -> 512 px (MIEB). 384-class resolution is the knee. Center-cropping 16:9 frames throws away 44% of the slide.
- **Model**: SigLIP 2 B/16 at ~576 tokens (NaFlex 32x18 grid = 512x288 for 16:9, or the 384 checkpoint with squash) is the evidence-backed quality pick; MobileCLIP2-S2 (current) is the efficiency tier and has no text-rich evidence. Decide with a 1-hour bake-off on LPM/SlideVQA.
- **Runtime**: Core ML fp16 on the Neural Engine, batch 1, image tower only (ANE reported ~10x less energy than GPU for ViT-B/16 on M2); interim PyTorch-MPS fp16 measured ~28 ms/frame and ~0.5 GB footprint if only the image tower is on MPS (1.7 GB if careless).
- **OCR**: Apple Vision `VNRecognizeTextRequest`, accurate, **language correction off** (~150 ms/720p frame, ANE-capable, clean code tokens); fast level is CPU-only and unusable for code. RapidOCR/PP-OCR (ONNX) as the cross-platform fallback. No per-frame VLM OCR.
- **Gate first**: slides stay up ~75 s on average, so a thumbnail diff + SSIM >= 0.85–0.90 gate removes ~96% of OCR/embedding work; store segments and re-use OCR text/vectors.
- **Fuse OCR text search with the dense vector**: BM25 over OCR text alone beats zero-shot CLIP-L/14@336 on slide retrieval (SlideVQA 54.3 vs 45.3, LPM 55.9 vs 45.4 NDCG@10).

---

## 1. Image-text embedding models

### 1.1 Key evidence: resolution dominates text-rich retrieval for CLIP-style encoders

MIEB (Massive Image Embedding Benchmark, ICCV 2025, arXiv 2504.10471), Table 15 "Document Understanding" = nDCG@5 averaged over 10 ViDoRe tasks (text query -> document-page image). Same family, same size, only input resolution changes **[V — extracted from the PDF]**:

| Model | Res | Doc. Understanding (ViDoRe avg nDCG@5) | Visual STS en (Spearman) |
|---|---|---|---|
| google/siglip-base-patch16-224 | 224 | 26.16 | 64.25 |
| google/siglip-base-patch16-256 | 256 | 31.66 | 66.16 |
| google/siglip-base-patch16-384 | 384 | 45.00 | 67.05 |
| google/siglip-base-patch16-512 | 512 | 52.06 | 67.69 |
| google/siglip-large-patch16-256 | 256 | 39.37 | 67.43 |
| google/siglip-large-patch16-384 | 384 | 53.32 | 69.51 |
| google/siglip-so400m-patch14-384 | 384 | 56.38 | 68.02 |
| openai/clip-vit-base-patch16 | 224 | 25.50 | 66.06 |
| openai/clip-vit-base-patch32 | 224 | 13.23 | 54.39 |
| openai/clip-vit-large-patch14 | 224 | 37.97 | 64.45 |
| laion CLIP-ViT-B-16-DataComp.XL | 224 | 27.02 | 68.47 |
| laion CLIP-ViT-B-32-laion2B | 224 | 16.86 | 59.53 |
| EVA02-CLIP-B-16 | 224 | 9.42 | 43.11 |
| jinaai/jina-clip-v1 | 224 | 17.64 | 62.62 |
| nomic-ai/nomic-embed-vision-v1.5 | 224 | 11.92 | 29.29 |
| royokong/e5-v (MLLM, 8B) | — | 62.69 | 79.30 |

Takeaways:
- A **B/16 at 512 px (52.1) beats a L/16 at 256 px (39.4)** and nearly matches L/16-384 on document retrieval. For slides/code, pixels-per-glyph matter more than model width. Going 224 -> 512 doubles doc-retrieval nDCG for the same 86 M-param tower.
- B/32 patch models are bad at text-rich content (13–17). Avoid /32 patches.
- EVA02-CLIP-B-16, nomic-embed-vision-v1.5 and jina-clip-v1 are weak on rendered text; drop them from consideration.
- Even the best CLIP-style encoders are well below MLLM embedders (E5-V 62.7, voyage-multimodal-3 71.1) on document pages. => **the dense embedding should not be relied on for "what words are on the slide"; that is OCR's job.** The embedding handles layout/visual semantics ("tree diagram", "bar chart", "code editor", "person at whiteboard").
- Source: https://arxiv.org/abs/2504.10471 (Tables 2, 12, 15); leaderboard https://hf.co/spaces/mteb/leaderboard

### 1.2 SigLIP 2 (arXiv 2502.14786): text-rich retrieval + NaFlex **[V — arXiv HTML v1, Table 1 & Table 7]**

Standard benchmarks, ViT-B/16 (86 M vision params), R@1:

| Model | Res (tokens) | IN-1k ZS | COCO T->I / I->T | Flickr T->I / I->T |
|---|---|---|---|---|
| OpenAI CLIP B/16 | 224 (196) | 68.3 | 33.1 / 52.4 | 62.1 / 81.9 |
| EVA-CLIP B/16 | 224 | 74.7 | 42.2 / 58.7 | 71.2 / 85.7 |
| SigLIP B/16 | 224 | 76.2 | 47.2 / 64.5 | 77.9 / 89.6 |
| DFN B/16 | 224 | 76.2 | 51.9 / – | 77.3 / – |
| **SigLIP 2 B/16** | 224 (196) | 78.2 | 52.1 / 68.9 | 80.7 / 93.0 |
| **SigLIP 2 B/16** | 256 (256) | 79.1 | 53.2 / 69.7 | 81.7 / 94.4 |
| **SigLIP 2 B/16** | 384 (576) | 80.6 | 54.6 / 71.4 | 83.8 / 94.9 |
| **SigLIP 2 B/16** | 512 (1024) | 81.2 | 55.2 / 71.2 | 84.5 / 95.5 |
| SigLIP 2 B/32 | 256 (64) | 74.0 | 47.2 / 63.7 | 75.5 / 89.3 |

OCR/document/screen retrieval (the paper's own text-rich set: TextCaps, HierText, SciCap, Screen2Words), B/16, R@1 T->I / I->T:

| Tokens | Variant | TextCaps | HierText | SciCap | Screen2Words |
|---|---|---|---|---|---|
| 64 | NaFlex | 30.4 / 57.5 | 3.4 / 6.4 | 5.2 / 4.0 | 6.4 / 11.0 |
| 144 | NaFlex | 36.5 / 65.8 | 5.7 / 10.3 | 13.5 / 11.8 | 13.9 / 25.4 |
| 256 | Square | 40.5 / 69.4 | 6.1 / 9.8 | 17.1 / 14.2 | 12.9 / 22.9 |
| 256 | NaFlex | 39.5 / 69.0 | 7.4 / 12.9 | 19.7 / 17.1 | 14.8 / 26.6 |
| 576 | Square | 43.6 / 73.0 | 7.5 / 12.0 | 23.3 / 19.4 | 14.1 / 24.8 |
| 576 | NaFlex | 41.6 / 71.8 | 8.7 / 14.1 | 24.3 / 21.0 | 15.3 / 26.7 |
| 1024 | Square | 44.7 / 74.7 | 8.1 / 14.6 | 25.2 / 20.7 | 14.5 / 25.3 |
| 1024 | NaFlex | 42.5 / 73.2 | 9.1 / 14.4 | 25.1 / 21.5 | 14.9 / 26.4 |

Reading:
- SciCap (scientific figures/charts <-> captions) is the closest proxy to "slide with the tree diagram": **17.1 @256 tok -> 23.3 @576 tok -> 25.2 @1024 tok** (square), i.e. +36% relative going 256 px -> 384 px, then only +8% more for 512 px at 1.8x the tokens. **384 px (576 tokens) is the knee.**
- NaFlex (aspect-preserving, 16:9-friendly) wins on HierText / SciCap / Screen2Words at <=576 tokens (e.g. SciCap 19.7 vs 17.1 at 256 tokens; Screen2Words 14.8 vs 12.9), loses slightly on TextCaps (natural photos w/ text). Paper: NaFlex "outperforms the standard variant on the majority of these retrieval benchmarks, in particular for small sequence lengths ... which tend to suffer more from aspect ratio distortion." Note that the square SigLIP 2 models *stretch* (non-aspect-preserving resize), they do not crop.
- NaFlex "interpolates fairly well between training resolutions, but does not extrapolate well". Trained seq lens: 128, 256, 576, 784, 1024.
- Source: https://arxiv.org/html/2502.14786v1

### 1.3 MobileCLIP2 (arXiv 2508.20691, TMLR 2025), Table 8 **[V — extracted from the PDF]**

All evaluated by Apple with OpenCLIP/DataComp eval code; latency = Core ML on iPhone 12 Pro Max (img + txt, ms); retrieval R@1.

| Model | Res | Params M (img+txt) | Latency ms (img+txt) | IN-1k | Flickr T->I / I->T | COCO T->I / I->T | Avg-38 |
|---|---|---|---|---|---|---|---|
| TinyCLIP-40M/32 | 224 | 39.7 + 44.5 | 3.0 + 1.9 | 59.8 | 59.1 / 76.1 | 33.5 / 48.7 | 51.2 |
| MobileCLIP2-S0 | 256 | 11.4 + 63.4 | 1.5 + 3.3 | 71.5 | 69.2 / 86.6 | 43.7 / 62.7 | 59.7 |
| OpenAI B/32 | 224 | 86.2 + 63.4 | 5.9 + 3.3 | 63.3 | 58.8 / 78.9 | 30.4 / 50.1 | 52.5 |
| SigLIP2-B/32 | 256 | 94.6 + 282.3 | 6.3 + 6.3 | 73.8 | 73.2 / 88.0 | 47.9 / 64.9 | 61.9 |
| MobileCLIP-S2 (v1) | 256 | 35.7 + 63.4 | 3.6 + 3.3 | 74.4 | 73.4 / 90.3 | 45.4 / 63.4 | 63.7 |
| **MobileCLIP2-S2** | 256 | 35.7 + 63.4 | 3.6 + 3.3 | 77.2 | 74.8 / 90.4 | 48.8 / 66.7 | 64.1 |
| OpenAI B/16 | 224 | 86.2 + 63.4 | 11.5 + 3.3 | 68.3 | 67.7 / 85.9 | 40.4 / 58.7 | 58.1 |
| EVA02-B/16 | 224 | 86.2 + 63.4 | – | 74.7 | 71.5 / 86.0 | 42.2 / 58.7 | 58.9 |
| MobileCLIP-B (v1) | 224 | 86.3 + 63.4 | 10.4 + 3.3 | 76.8 | 77.3 / 91.4 | 50.6 / 68.8 | 65.2 |
| MobileCLIP2-B | 224 | 86.3 + 63.4 | 10.4 + 3.3 | 79.4 | 76.5 / 89.7 | 49.9 / 67.5 | 65.8 |
| SigLIP-B/16-256 | 256 | 92.9 + 110.3 | 11.4 + 5.8 | 76.5 | 75.0 / 90.4 | 48.4 / 66.1 | 62.3 |
| **SigLIP2-B/16** | 224 | 92.9 + 282.3 | 9.9 + 6.3 | 78.5 | 79.3 / 93.1 | 53.2 / 69.4 | 64.6 |
| **SigLIP2-B/16-256** | 256 | 92.9 + 282.3 | 11.4 + 6.3 | 79.3 | 80.2 / 93.2 | 54.1 / 70.8 | 64.6 |
| MobileCLIP-S3 (v1) | 256 | 125.1 + 123.6 | 8.0 + 6.6 | 78.3 | 77.9 / 93.1 | 51.3 / 68.8 | 66.3 |
| MobileCLIP2-S3 | 256 | 125.1 + 123.6 | 8.0 + 6.6 | 80.7 | 77.3 / 91.6 | 50.9 / 68.4 | 66.8 |
| MobileCLIP2-S4 | 256 | 321.6 + 123.6 | 19.6 + 6.6 | 81.9 | 78.0 / 92.4 | 51.5 / 69.3 | 67.5 |
| SigLIP2-L/16-256 | 256 | 316.0 + 565.6 | 38.2 + 19.8 | 82.3 | 81.8 / 94.6 | 54.7 / 72.0 | 68.3 |

Notes:
- The paper itself says: "our models pretrained on DFNDR-2B do not always achieve state-of-the-art retrieval performance ... bias of DFNDR-2B dataset towards zero-shot classification tasks and particularly ImageNet-1k ... models trained on DataComp, WebLI, and their derivatives may achieve higher retrieval performance". I.e. **for retrieval, SigLIP 2 (WebLI) > MobileCLIP2 at the same size**, and MobileCLIP (v1) S3/S4/B are as good as or better than the v2 versions on Flickr/COCO retrieval.
- MobileCLIP2-S2 is the efficiency sweet spot: 3.2x faster image tower than SigLIP2-B/16-256 (3.6 vs 11.4 ms) and 2.6x fewer image params, at -5.4 pts COCO T->I and -5.4 pts Flickr T->I. Text tower is the standard 63 M CLIP-base (77 tokens, English only).
- **No MobileCLIP/MobileCLIP2 numbers exist on any text-rich benchmark (TextCaps/SciCap/Screen2Words/ViDoRe/MIEB) that I could find [U].** All MobileCLIP2 small models are trained and evaluated at 256 px only (S0–S4), 224 for B/L. MCi encoders are FastViT-style conv/attention hybrids so they will *run* at other resolutions, but accuracy off the training resolution is unreported.
- SigLIP 2 text tower: 282 M params, most of it the 256k-vocab Gemma-tokenizer embedding table (256k x 768 = 197 M); it is only needed at query time and can be lazily loaded / kept fp16. Multilingual (useful if lectures/queries are not English); MobileCLIP is English-only.
- Licences: SigLIP 2 Apache-2.0; PE-Core Apache-2.0; MobileCLIP/MobileCLIP2 weights carry the `apple-amlr` licence tag on Hugging Face (**[V]** tag via HF API for `apple/MobileCLIP2-S2` and `timm/MobileCLIP2-S2-OpenCLIP`; licence terms themselves not re-read today — check before distributing weights).
- Source: https://arxiv.org/abs/2508.20691 ; https://github.com/apple/ml-mobileclip ; https://huggingface.co/apple/MobileCLIP2-S2

### 1.4 Meta Perception Encoder (PE-Core, arXiv 2504.13181) **[V — perception_models README]**

| Model | Vision params | Text params | Dim | Res | IN-1k | COCO T->I |
|---|---|---|---|---|---|---|
| PE-Core-T/16-384 | ~10 M | ~40 M | 512 | 384 | 62.1 | 33.0 |
| PE-Core-S/16-384 | ~20 M | ~40 M | 512 | 384 | 72.7 | 42.6 |
| PE-Core-B/16-224 | ~90 M | ~310 M | 1024 | 224 | 78.4 | 50.9 |
| PE-Core-L/14-336 | ~320 M | ~310 M | 1024 | 336 | 83.5 | 57.1 |

- PE-Core-S/16-384 is interesting on paper: a ~20 M ViT-S at **384 px native** (576 tokens), 32-token text context. But COCO T->I 42.6 is well below MobileCLIP2-S2 (48.8) and SigLIP2-B/16 (53–55). No text-rich numbers published for T/S. 32-token text context is short but fine for search queries. B/16 has a 310 M text tower (heavier than SigLIP 2's).
- Loadable in the installed open_clip 4.2.2 as `PE-Core-T-16-384`, `PE-Core-S-16-384`, `PE-Core-B-16`, `PE-Core-L-14-336` (pretrained tag `meta`) **[V — `open_clip.list_pretrained()` in the project venv]**.
- Source: https://github.com/facebookresearch/perception_models/blob/main/apps/pe/README.md

### 1.5 What the installed open_clip 4.2.2 can load today **[V — local check, no downloads]**

`MobileCLIP2-S0/S2/B/S3/S4/L-14 (dfndr2b)`, `MobileCLIP-S1/S2/B (datacompdr)`, `ViT-B-16-SigLIP2 / -256 / -384 / -512 / -naflex (webli)`, `ViT-B-32-SigLIP2-256`, `ViT-L-16-SigLIP2-256/384/512`, `ViT-SO400M-16-SigLIP2-*` (incl. naflex), `PE-Core-T-16-384 / S-16-384 / B-16 / L-14-336 (meta)`. No TULIP or TinyCLIP entries.

### 1.6 Other candidates (short verdicts)

| Model | Verdict | Evidence |
|---|---|---|
| OpenAI CLIP B/16, B/32 | superseded; B/32 very weak on text-rich (ViDoRe 13.2) | MIEB Table 15 **[V]** |
| TinyCLIP (ViT-40M/32, 61M/32) | weak retrieval (COCO T->I 33.5–36.5), /32 patches | MobileCLIP2 Table 8 **[V]** |
| EVA02-CLIP-B/16 | worst B/16 on rendered text (ViDoRe 9.4, vSTS 43.1) | MIEB **[V]** |
| nomic-embed-vision-v1.5 | very weak on rendered text (ViDoRe 11.9, vSTS 29.3) | MIEB **[V]** |
| jina-clip-v1 | weak on documents (17.6) | MIEB **[V]** |
| jina-clip-v2 | 865 M params (304 M vision + 561 M text), 512 px; document-aware training but far too heavy for a background task | arXiv 2412.08802 **[S]** |
| jina-embeddings-v5-omni-nano | 354 M, uses the SigLIP 2 base image tower (so no better visual front-end than SigLIP 2 B/16 itself) | Elastic/Jina announcement **[S]** |
| TULIP | not in open_clip 4.2.2's registry; found no compact-model text-rich numbers | **[U]** — not evaluated |
| MLLM embedders (E5-V, VLM2Vec, DSE, ColPali/ColQwen) | much better on slides/documents but 3–8 B params | MIEB **[V]**, arXiv 2509.15211 **[V]** |

### 1.7 Letterbox vs crop vs squash vs NaFlex for 16:9 frames

- **Center-crop (open_clip default for MobileCLIP2) discards 44% of a 16:9 frame** (only the central 56% of the width survives). Never use it for slides.
- **Letterbox to a square** keeps everything but wastes 44% of the tokens on padding and shrinks glyphs: at 256 the slide content is only 256x144 px; at 384, 384x216 px.
- **Squash (aspect-distorting resize)** uses all tokens; it is what SigLIP/SigLIP 2 fixed-resolution checkpoints are trained with (the paper's "aspect ratio distortion" remark, **[V]**; exact preprocessing from memory **[U]**), so for `ViT-B-16-SigLIP2-384` *squash is the in-distribution choice, not letterbox*.
- **NaFlex** is aspect-preserving by design: a 16:9 frame at max 576 patches becomes a 32x18 patch grid = **512x288 px of real content**, i.e. 1.8x the content pixels of letterbox-384 at the same token count; at 256 patches (~21x12 = 336x192 px) it roughly matches letterbox-384's content resolution with 44% of the tokens. SigLIP 2's own table (§1.2) shows NaFlex ahead on the screen/figure/dense-text sets at <=576 tokens.
- **MobileCLIP2-S2 accepts arbitrary H x W** (verified locally: 384x384, 512x512, 288x512, 360x640 all run and return 512-d embeddings; MPS batch-1 latency stayed ~28 ms at every size, i.e. dispatch-bound). On one synthetic slide (tree diagram + Python code; `/tmp` script, n=1 — **anecdotal**) cosine to the matching prompts was:

  | Preprocess | "tree diagram" | "python code" | "binary search trees" (title text) | distractors (chart / talking head / whiteboard) |
  |---|---|---|---|---|
  | default resize+center-crop 256 | 0.323 | 0.291 | 0.401 | 0.06 / 0.08 / 0.17 |
  | letterbox 256 (gray) | 0.275 | 0.259 | 0.455 | 0.07 / 0.06 / 0.12 |
  | squash 256x256 | 0.301 | 0.267 | 0.472 | 0.08 / 0.06 / 0.13 |
  | native 16:9 288x512 | 0.292 | 0.278 | 0.435 | 0.09 / 0.08 / 0.17 |
  | letterbox 384 / 512 | 0.284 / 0.284 | 0.294 / 0.299 | 0.433 / 0.413 | slightly higher distractors |

  All variants rank the three true prompts above the three distractors; letterbox has the lowest "diagram" score. This does not establish accuracy off the 256 px training resolution — needs the bake-off in §5.2.

### 1.8 Recommendation (Q1)

1. **Quality default: SigLIP 2 B/16 at ~576 tokens** — `ViT-B-16-SigLIP2-naflex` (webli) with a fixed 32x18 patch grid for 16:9 frames (512x288), or, if NaFlex is awkward to export, `ViT-B-16-SigLIP2-384` with squash-resize. 93 M image params, 768-d, Apache-2.0, multilingual text tower. Rationale: the best compact family on retrieval (COCO T->I 54.6 @384 vs 48.8 for MobileCLIP2-S2), the only compact family with published text-rich numbers and trained high-res / aspect-preserving checkpoints, and resolution is the dominant lever on text-rich content (§1.1, §1.2). 384-class resolution is the knee; 512 adds little for 1.8x tokens.
2. **Efficiency tier / current baseline: MobileCLIP2-S2** (`MobileCLIP2-S2`, dfndr2b; 35.7 M image params, 512-d). ~3x cheaper image tower, already working locally. Change preprocessing from center-crop to squash or native-16:9 (288x512) — decide by the bake-off. Caveats: no text-rich evidence, English-only, `apple-amlr` licence tag **[V via HF API]** (research-oriented licence terms — read before distributing; terms not re-read today **[U]**).
3. Not recommended: B/32 anything, EVA02-B, nomic-embed-vision, jina-clip, TinyCLIP, PE-Core-T. PE-Core-S/16-384 is the only other one worth including in the bake-off (~20 M ViT-S at native 384, Apache-2.0).
4. Because change-gating (§4) cuts inference to roughly one frame per slide (~1/75 s in LPM), **per-frame cost is nearly irrelevant to power; choose on accuracy and resident memory** (see §2.5 for the arithmetic).
5. Whatever the encoder, the dense vector should be fused with OCR text search (§5.1): OCR-BM25 alone beats zero-shot CLIP-L/14@336 on slide retrieval.

---

## 2. Runtime on Apple Silicon

### 2.1 Local measurements on this machine (MobileCLIP2-S2, cached weights; torch 2.15 MPS)

Conditions: M2 Max, macOS 26.3.1, **on battery with Low Power Mode on** (`pmset`: powermode 1), moderate background load — so absolute times are pessimistic vs the 65 ms / batch-16 the project measured earlier. Scripts were throw-away in `/tmp/tl_checks`. **[V — measured today]**

| Config | Result |
|---|---|
| MPS fp32, image tower, batch 1 @256 | **~28–29 ms** (same at 384, 512 and 288x512 => dispatch/overhead-bound, not compute-bound) |
| MPS fp32 batch 4 / 16 @256 | 37 ms / 140 ms |
| MPS fp16 (`model.half()`) batch 1 / 4 / 16 | 29 / 32 / 110 ms; cosine vs fp32 = 0.99999 on a real slide image |
| MPS fp16 on out-of-range input (`randn`) | **NaN** — fp16 overflows on inputs outside [0,1]; fine on real images, but assert finiteness in production |
| MPS text tower fp32, batch 1 | 7 ms |
| CPU fp32 image tower, batch 1 | 280–400 ms (Low Power Mode; more threads did not help; reparameterizing made no real difference) |
| Process footprint: `import torch, open_clip` only | ~290 MB |
| + full model on CPU fp32 | ~670–760 MB |
| + **image tower only** on MPS, batch 1 only | **~500–560 MB** footprint (MPS driver pool 150–200 MB) |
| + full model on MPS after batch-16 / 512 px runs | **1.6–1.7 GB** footprint (MPS driver pool ~1.2 GB — the MPS allocator caches peak allocations) |

Lessons for the PyTorch path: keep only `model.visual` on MPS, drop the CPU copy, use batch <= 4, call `torch.mps.empty_cache()` after bursts (or cap with `PYTORCH_MPS_HIGH_WATERMARK_RATIO`), load the text tower lazily on first query. fp16 halves weight memory with no measurable embedding change; bf16 on MPS not tested **[U]**. Batching buys little at this duty cycle (1 frame per several seconds): batch 1 is already overhead-bound.

### 2.2 Core ML / Neural Engine

- **Apple ships Core ML packages only for MobileCLIP v1**: `apple/coreml-mobileclip` has `mobileclip_{s0,s1,s2,blt}_{image,text}.mlpackage` (last modified 2024-11-19); weights: S2 image 71 MB, S2 text 127 MB, S0 image 23 MB, B-LT image 173 MB. **No official MobileCLIP2 Core ML export** in the apple/ org as of today (the 30-odd `apple/MobileCLIP2-*` repos are PyTorch/open_clip checkpoints and CoCa captioners). **[V — HF API listing]**. MobileCLIP2-S2 has the same MCi2 + base-text architecture as v1-S2 (identical params/latency in Table 8), so Apple's v1 conversion recipe should apply after `reparameterize_model` **[U — not attempted]**. https://huggingface.co/apple/coreml-mobileclip
- Community Core ML conversions of the SigLIP 2 B/16 image tower exist: `batmac/ViT-B-16-SigLIP2-Image-CoreML` (fp16 185 MB, 8-bit 92 MB, 6-bit 69 MB **[V sizes via HF API]**; card claims ~133 img/s fp16, hardware unstated **[S]**), `hackerker-roylo/siglip2-base-image-8bit-coreml`, and an ONNX fp16 build for ORT's CoreML EP (`ChaseLean/siglip2-base-patch16-256-coreml-fp16`) **[S]**. Third-party artifacts — convert our own rather than trusting them.
- Apple's published latencies are Core ML on iPhone 12 Pro Max: MobileCLIP2-S2 image 3.6 ms, SigLIP2-B/16-256 image 11.4 ms, text 3.3 / 6.3 ms **[V, Table 8]**. An M2's 16-core ANE is the same generation class or newer, so expect similar or better **[U]**; B/16 at 576 tokens should be ~2.5–3x the 256-token figure, i.e. ~30–40 ms **[U]**.
- **Energy**: "Apple Neural Engine: Architecture, Programming, and Performance" (arXiv 2606.22283, 2026; single third-party preprint, GPU-baseline framework not named — treat as indicative) reports on **M2: ViT-B/16 forward = 67.9 mJ on ANE vs 714.3 mJ on GPU (10.5x)**, ResNet-18 2.6 vs 22.3 mJ (8.5x); ANE rail "never exceeds about 6 W" vs 13–21 W for the GPU on the same workloads; ANE idle ~0 W (rail off); ANE is fp16 end-to-end; attention at S=197 is 4.0x more efficient per FLOP on ANE than GPU (Tables 10.x). Throughput crossover where the GPU overtakes the ANE is ~batch 6 for self-attention and ~batch 23 for an encoder block; the *energy* crossover comes later or never (§11.6). **[V — read from the arXiv HTML]** https://arxiv.org/abs/2606.22283 . A second preprint (arXiv 2611.19101) gives 8.5 W ANE vs 16.0 W GPU on a ViT block **[S]**.
- Why ANE fits this workload: batch-1, fixed-shape, fp16, infrequent bursts; it does **not** compete with Chrome for the GPU (compositing — and any software-decoded video path — lands on GPU/CPU; hardware decode uses the media engine where the codec is supported **[U — from memory]**); it still shares DRAM bandwidth, but one 20–50 GFLOP inference every several seconds is noise against 400 GB/s.
- Constraints: static input shapes (fix the NaFlex grid at 32x18), compile-on-first-load (cached afterwards, so warm the model at service start), `compute_units` is a hint not a guarantee — verify placement with Xcode's Core ML performance report or `MLComputePlan`; ops that don't lower fall back to CPU/GPU silently. Whether a stock (non-ANE-optimised) ViT-B/16 at 576 tokens stays fully on the ANE is **unverified [U]**; if it does not, use `CPU_AND_GPU` or the hybrid MobileCLIP encoder (which Apple designed for it).
- Resident memory for a Core ML image tower was **not measured** (coremltools is not installed in the venv). Expectation **[U]**: weights are mmapped (71 MB S2 / 185 MB SigLIP2-B fp16) plus tens of MB of runtime; a service process that imports `coremltools` + numpy + PIL but **not torch** avoids the ~290 MB torch baseline and the MPS cache growth measured above.

### 2.3 MLX and ONNX Runtime

- **MLX**: GPU (Metal) only — no ANE. `mlx-embeddings` supports SigLIP/SigLIP 2 (and ColPali-style) models and `mlx-community` hosts SigLIP 2 conversions (e.g. `siglip2-base-patch16-224-8bit`, `siglip2-so400m-patch16-384`); **no MobileCLIP support found**; an Oct-2026 issue reports the single-tower (image-only / text-only) SigLIP embedding path broken in mlx-embeddings 0.1.0 **[S]** (https://github.com/jundot/omlx/issues/4850). Lower overhead than torch-MPS is plausible but it has the same GPU power profile and contends with Chrome; no reason to prefer it over Core ML here.
- **ONNX Runtime + CoreML EP**: works for these encoders and is the natural **cross-platform** packaging (same ONNX runs on DirectML/CUDA/CPU elsewhere). The EP partitions the graph and unsupported nodes fall back to CPU; needs static shapes and the MLProgram format to reach the ANE **[U — from memory, not re-checked today]**. Slightly worse than native Core ML on Mac (extra copies, partitioning), better than CPU-only.

### 2.4 Quantization

| Scheme | Reported effect | Source |
|---|---|---|
| fp16 (weights + activations) | cosine 0.99999 vs fp32 on MPS (local); ANE-native | **[V local]** |
| 8-bit k-means palettization (weights) | ~0.997 cosine vs fp16; "no meaningful ranking change" on real photos; 185 -> 92 MB | community model cards **[S]** — not benchmark recall |
| 6-bit palettization | slight reshuffling of near-ties; text encoders may fail to palettize (inf-valued weights) | **[S]** |
| 4-bit palettization | 0.79 cosine — unusable for retrieval | **[S]** |
| linear INT8 (unspecified method) / dynamic INT8 PTQ | cosine dropped to 0.86 in one set of conversion notes; 0.42 final-layer agreement for CLIP B/32 in arXiv 2605.26415 | **[S]** |
| general caution | arXiv 2609.24322: aggregate recall hides churn — at 4-bit weights ~25% of top-1 results flip while R@1 moves ~1 pt | **[S]** |

No source gives Recall@k for fp16 vs 8-bit vs 6-bit on MobileCLIP/SigLIP 2 under coremltools. Recommendation: **fp16 everywhere by default** (the image-tower weights are only 71–185 MB, so there is little to gain); optionally 8-bit-palettize the image tower after checking top-10 overlap >= 0.95 against fp16 on our own frames; do not go below 8 bits; never quantize activations for an embedding model; index and query must use the same variant (re-embed if the variant changes).

### 2.5 Power arithmetic (why per-frame cost barely matters once gated) **[U — estimate from the numbers above]**

ViT-B/16 @224 (196 tokens) ~68 mJ on ANE / ~714 mJ on GPU (M2). At 576 tokens, ~3x: ~0.2 J (ANE) / ~2.1 J (GPU). Ungated at one frame per 3 s: ~0.07 W (ANE) / ~0.7 W (GPU). Gated to one frame per slide (LPM average: 187 h / 9,031 slides = ~75 s per slide): **~3 mW (ANE) / ~30 mW (GPU)**. OCR at ~150 ms per unique frame adds a similar order. Video playback itself draws several watts. So: gating first, ANE second, model size a distant third.

### 2.6 Recommendation (Q2)

- **Target runtime: Core ML mlprogram, fp16, `compute_units=CPU_AND_NE`, batch 1, static shape, image tower only in the always-on process; warm at startup.** Text tower loaded lazily at query time (Core ML or CPU; 3–7 ms per query).
- **Interim / fallback: current PyTorch MPS path in fp16**, image tower only, with the memory hygiene from §2.1 (~0.5 GB footprint, ~28 ms per frame).
- **Cross-platform fallback: ONNX Runtime** (CoreML EP on Mac, DirectML/CUDA/CPU elsewhere), fp16 ONNX.
- Skip MLX. Keep quantization at fp16 unless memory becomes a problem.

---

## 3. OCR for slides and code on macOS

### 3.1 Local findings on this machine (pyobjc 13.1, macOS 26.3.1) **[V — run today]**

API surface:
- `VNRecognizeTextRequest`: supported revisions `[1, 2, 3]`, default 3 (no revision 4 on macOS 26.3.1). Accurate level supports 30 languages (en, fr, it, de, es, pt-BR, zh-Hans/Hant, yue, ko, ja, ru, uk, th, vi, ar, tr, id, cs, da, nl, no/nb/nn, ms, pl, ro, sv); **fast level only 6** (en, fr, it, de, es, pt-BR). Defaults: accurate, `usesLanguageCorrection=True`, `minimumTextHeight=0.0`, `automaticallyDetectsLanguage=False`.
- **Compute devices** (`supportedComputeStageDevicesAndReturnError`): **accurate = Neural Engine, GPU or CPU; fast = CPU only.** So accurate-level Vision OCR is ANE-capable and can be pinned with `setComputeDevice_forComputeStage_`; the fast path burns CPU.
- The Swift `RecognizeDocumentsRequest` (macOS 26) is **not visible to the Objective-C runtime** (`objc.lookUpClass("RecognizeDocumentsRequest")` fails), so pyobjc cannot call the public Swift API. However the **private ObjC class `VNRecognizeDocumentsRequest` exists and works from pyobjc**: it returned one `VNDocumentObservation` whose `getTranscript()` contained the whole slide's text in ~195 ms, and it advertises ANE/GPU/CPU. It is undocumented/private (can break in any OS update); the supported route to the document API is a ~50-line Swift helper (CLI or dylib) returning JSON.
- `VKCImageAnalyzer` / `VKCImageAnalyzerRequest` (the private classes behind Live Text, used by `ocrmac`'s `livetext` mode and OCRmyPDF-AppleOCR) are present in the runtime; not exercised.

Accuracy/latency on one synthetic 1280x720 slide (title, tree diagram with 9 single-character node labels in circles, 13 lines of 17 px Menlo code on a dark panel, footer). Median of 3 warm runs, Low Power Mode; **n = 1 image, indicative only**:

| Setting | Time | Node labels found | Code lines exact (whitespace-insensitive) |
|---|---|---|---|
| accurate, language correction ON (default) | 220 ms | 5/9 | 11/13 — but inserts spaces: `def insert (node, key) :` |
| **accurate, language correction OFF** | **151 ms** | 5/9 | 11/13, clean: `def insert(node, key):` |
| fast, correction OFF | 36 ms | 1/9 | 5/13 |
| accurate, OFF, minimumTextHeight 0.01 | 150 ms | 5/9 | 11/13 (no change) |
| accurate, OFF, minimumTextHeight 0.05 | 142 ms | **0/9** | 11/13 |
| accurate, OFF, frame upscaled 2x (2560x1440) | 183 ms | 4/9 | 11/13 (no gain) |
| accurate, OFF, JPEG q60 720p | 147 ms | 4/9 | 11/13 |
| accurate, OFF, **480p** JPEG q60 | 100 ms | 0/9 | 9/13 |
| accurate, OFF, 480p JPEG upscaled 2x | 168 ms | 2/9 | 10/13 |
| fast, OFF, 480p | 28 ms | 0/9 | 1/13 |
| private `VNRecognizeDocumentsRequest` | 195 ms | similar (M, F, B, X, 7 + stray "(H)", "9") | correction-style spacing in code |

Observations:
- **Turn language correction OFF**: ~30% faster and it stops mangling code punctuation/spacing. Residual errors are confusable glyphs that no setting fixed: `0o106` -> `00106`, `"l1O0"` -> `"1100"`, `O(log n)` -> `0(log n)`.
- **Fast level is not usable** for code or small labels (and is CPU-only, 6 languages).
- **Single characters inside shapes are a detector weakness** (5/9 at best, matching what the project already saw). Upscaling and `minimumTextHeight` do not fix it; raising `minimumTextHeight` makes it worse. Single characters are poor keyword-search terms anyway; the dense embedding is what should find "the tree diagram".
- **Frame resolution matters more than any knob**: at 480p code accuracy drops and node labels vanish; a 2x Lanczos upscale recovers a little. Capture at the video's native resolution (aim >= 720p); upscale 2x only when the source is < ~540p.

### 3.2 Published comparisons

- Small macOS corpus test (GitHub PR tomcardoso/watchdog#829; born-digital and scanned pages, not slides): text lost Vision 0.93% / 1.12%, Tesseract 1.15% / 1.15%, EasyOCR 5.38% / 7.97%; identifier accuracy on scans Vision 91.0%, Tesseract 95.5%, EasyOCR 61.8%; speed 1.4 / 2.6 / 11.8 s per page **[S — snippet only; RapidOCR and Vision-without-correction rows not seen]**. https://github.com/tomcardoso/watchdog/pull/829
- A DEV write-up reports the WWDC25 document API dropping code-like lines and recommends `VNRecognizeTextRequest` with correction off for on-screen code **[S, anecdotal]**. https://dev.to/nivdvir/building-a-real-time-screen-reader-on-macos-that-actually-works-471
- **PP-OCRv6** (arXiv 2606.13108, June 2026 — newer than PP-OCRv5) Table 6, in-house recognition benchmark **[V — extracted from the PDF; vendor's own benchmark]**:

  | Model | Rec params | W-Avg | Printed EN | Screen | Special chars |
  |---|---|---|---|---|---|
  | PP-OCRv5_mobile | — | 73.7 | 86.0 | 57.6 | 54.8 |
  | PP-OCRv5_server | 21 M | 78.1 | 85.1 | 68.1 | 56.8 |
  | PP-OCRv6_tiny | 1.1 M | 73.5 | 88.4 | 71.2 | 57.1 |
  | PP-OCRv6_small | 5.2 M | 81.3 | 93.3 | 79.7 | 60.2 |
  | PP-OCRv6_medium | — | 83.2 | 94.1 | 82.5 | 61.7 |
  | Qwen3-VL-235B / Gemini-3.1-Pro / GPT-5.5 | huge | 74.9 / 71.4 / 64.2 | 86.2 / 90.5 / 82.2 | 73.8 / 73.2 / 67.7 | — |

  End-to-end det+rec latency on **Apple M4, ONNX Runtime (CPU)**, s/image over 200 mixed images incl. disk I/O (Table 9): v6_tiny **0.35**, v5_mobile 1.10, v6_small 1.29, v6_medium 5.55, v5_server 7.20 (PaddlePaddle backend is 3–5x slower on M4). Hallucination benchmark: PP-OCRv6 86.8–93.2% vs big VLMs 72.6–85.0%.
- PP-OCRv5 sizes: mobile det 4.7 MB + rec 16 MB; server det 84 MB + rec 81 MB **[S]**. An ncnn port reports ~92 ms and ~106 MB peak for v5 mobile on a simple image (hardware unstated) **[S]**.
- Slide-retrieval paper (§5.1) used plain Tesseract for OCR-BM25 and still beat CLIP-L — retrieval is tolerant of moderate OCR noise.

### 3.3 Engine-by-engine verdict

| Engine | Slides/code quality | Latency on M-series | Memory / deps | ANE? | Verdict |
|---|---|---|---|---|---|
| **Apple Vision `VNRecognizeTextRequest` accurate** | good on titles, prose, 17 px code; weak on isolated single glyphs | ~150 ms / 720p frame (local) | system framework, no model download; pyobjc only | **yes** (ANE/GPU/CPU) | **primary** |
| Vision fast | poor on code/small text | ~30 ms | same | no (CPU) | no |
| Vision `RecognizeDocumentsRequest` (Swift, macOS 26) | adds paragraphs/lists/tables structure; reported to drop code-like lines [S] | ~195 ms via private ObjC twin (local) | needs Swift helper (public) or private class (pyobjc) | yes | optional later, for structure |
| Live Text (`ImageAnalyzer` / `VKCImageAnalyzer`) | same model family as Vision; better with vertical CJK [S] | not measured | Swift-only publicly; private class via pyobjc (`ocrmac` `livetext`) | presumably [U] | no advantage for our case |
| `ocrmac` | thin wrapper over the two above | — | adds a dependency for ~30 lines we already have | — | not needed |
| **RapidOCR (ONNX Runtime) + PP-OCRv5 mobile / PP-OCRv6 small-tiny** | strong on printed EN and screen text; v6_small 93.3 / 79.7 | ~0.35–1.3 s per image on M4 CPU (vendor); CoreML-EP speedup unverified [U] | ~20–80 MB models + onnxruntime | only via CoreML EP, partial [U] | **cross-platform fallback** |
| PaddleOCR (PaddlePaddle runtime) | same models | 3–5x slower than ORT on M4 [V] | heavy framework | no | use RapidOCR/ORT packaging instead |
| Tesseract 5 | fine on clean light-background text; needs binarisation for dark code themes [U] | ~2.6 s/page [S] | small, CPU | no | last-resort fallback |
| EasyOCR | clearly worse and slowest [S] | ~12 s/page [S] | torch | no | no |
| docTR | not evaluated today [U] | — | torch/TF | no | no reason to prefer |
| Small VLM OCR (GOT-OCR2, Florence-2, SmolDocling, Granite-Docling, PaddleOCR-VL, olmOCR, ...) | best for formulas/tables/reading order; hallucination risk | autoregressive: seconds per frame, 0.5–8 GB [U — not measured today] | large | no (GPU via MLX/torch) | not for per-frame background use; possible opt-in "deep OCR" of unique slides on AC power |

### 3.4 Recommendation (Q3)

- **Primary: Apple Vision `VNRecognizeTextRequest`** — `recognitionLevel = accurate`, `revision = 3`, **`usesLanguageCorrection = False`**, `recognitionLanguages = ["en-US"]` (+ user-selected languages), `automaticallyDetectsLanguage = False`, `minimumTextHeight` left at 0, `customWords` unused (Apple documents it as ignored when language correction is off — from memory **[U]**), full native-resolution frame (>= 720p; 2x upscale if < 540p), keep per-line boxes + confidence, drop lines with confidence < ~0.3. Run only on changed frames (§4). Expect ~150 ms per unique frame, ANE-capable, no extra resident model in our process beyond what Vision maps.
- Index OCR text with **SQLite FTS5 using the trigram tokenizer** (substring/typo-tolerant, good for identifiers like `node.left`), and normalise confusables at index + query time (`O/0`, `l/1/I`) for code-like tokens.
- **Cross-platform fallback: RapidOCR on ONNX Runtime** with PP-OCRv5 mobile today, PP-OCRv6 small (or tiny for speed) once packaged — verify availability in the RapidOCR release you pin **[U]**.
- Do not use a VLM OCR per frame.

---

## 4. Skipping near-duplicate frames (static slides)

### 4.1 Evidence

Literature / practice on slide-transition detection:
- **SSIM threshold ~0.85 between consecutive sampled frames** is used as the visual fallback in "A Slide Annotation System with Multimodal Analysis for Video Presentation Review" (MDPI Algorithms 19(2):110, 2026; calibrated on 250 transitions + 800 static sequences). Pure SSIM frame-differencing alone scored F1 ~0.89 there **[S]**. https://www.mdpi.com/1999-4893/19/2/110 . Hobby pipelines use similar values (e.g. 0.82) **[S]**.
- **SliTraNet** (arXiv 2202.03540): two-stage CNN; stage 1 is essentially a learned frame-difference detector; their classical baseline is a *blurred* frame difference (21x21 Gaussian, gray/RGB); a segment must be stable for **8 frames** to count as a static slide; full pipeline ~90% F1 on 14 lecture videos **[S]**. https://arxiv.org/abs/2202.03540
- Older work: sample every ~300 ms, YUV differencing with a **lecturer-motion mask** and a fixed changed-pixel-count threshold **[S]** (https://www.researchgate.net/publication/4317822). Known failure cases for plain differencing: picture-in-picture speaker overlay, camera switches, incremental slide "builds" (bullet-by-bullet) **[S]** (https://www.researchgate.net/publication/326399998).
- Subtitle/text-region differencing (PMC10236396) gets per-video F1 0.92–1.0 by thresholding the difference of text regions only **[S]**.

### 4.2 Recommendation (Q4)

**Yes — gate everything on a cheap change detector, and store segments, not frames.** In LPM the average slide stays up ~75 s (187 h / 9,031 slides, derived from **[S]** figures), so at one sample per 3 s roughly 24 of 25 samples are redundant.

Detector (all on a tiny grayscale thumbnail; cost well under 1 ms; ideally stage A runs **inside the extension** on a canvas so unchanged frames are never JPEG-encoded or POSTed):

- **Stage A — block-wise blurred pixel difference vs the last *indexed* keyframe** (not vs the previous sample, to avoid drift through slow fades and incremental builds). Thumbnail 64x36 gray, 3x3 box blur, 8x8 grid of blocks. Compute global mean-abs-diff (MAD) and per-block MAD.
  - unchanged if global MAD < ~2/255 **and** no block MAD > ~6/255;
  - "local change" if < ~10–15% of blocks changed (cursor, typing, picture-in-picture speaker, laser pointer);
  - otherwise "changed".
  This is the classical blurred-frame-difference baseline used in SliTraNet, plus the block/motion-mask idea from the older slide-matching work. Blocks that changed in each of the last k samples (speaker inset) can be masked out.
- **Stage B — confirm with SSIM on a 160x90 thumbnail** when stage A is borderline: **SSIM >= 0.85–0.90 => same slide** (0.85 is the published calibrated value; start at 0.90 because missing a new bullet is worse for us than one extra OCR call).
- **dHash (64-bit) as the persistent duplicate key**: Hamming <= ~4 => duplicate of an existing keyframe (also catches the lecturer flipping *back* to an earlier slide — reuse its OCR/embedding and just add a time span); >= ~10 => different. dHash alone is too coarse to see a single added bullet, so use it for dedup lookup, not as the only trigger. (Hamming cut-offs are common practice, not from the lecture literature **[U]**.)
- **Debounce**: when a change fires, wait for the next sample (or grab one more frame ~0.5 s later) and require it to match before indexing, so transitions, animations and mid-scroll frames are not indexed (SliTraNet requires 8 stable frames at its frame rate).
- **Do not use embedding cosine as the trigger** — it costs the compute we are trying to skip. Use it *after* embedding as an index-level merge: if cosine to the previous keyframe > ~0.98 and OCR-token Jaccard > ~0.9, extend the previous segment instead of inserting a new row **[U — starting thresholds]**.
- **Policies by case**:
  - unchanged => no OCR, no embedding; extend the current segment's `t_end` (**re-use the previous OCR text and vector**);
  - local change only => same segment; refresh OCR at most every ~15–30 s (so live-typed code eventually gets indexed), no re-embed;
  - changed + stable => OCR + embed, new segment;
  - **slide builds**: if the new OCR text is a superset of the previous segment's, replace the previous keyframe/text and keep one segment spanning both;
  - **continuous motion** (talking head, demo video): the detector fires every sample — rate-limit to one embedding per ~10–15 s, and skip OCR while the last OCR returned < ~3 words or the zero-shot tag says "person / natural video".
- Schema consequence: `segments(video_id, t_start, t_end, dhash, thumb, embedding, ocr_text, frame_type)`.

All numeric thresholds other than SSIM 0.85 are engineering starting points to be tuned on a handful of real lecture videos (LPM provides slide-change ground truth); they are not taken from the literature.

---

## 5. Lecture-video / slide retrieval research

### 5.1 The most directly relevant result: OCR+BM25 beats zero-shot CLIP on slides **[V — extracted from the PDF]**

"What's the Best Way to Retrieve Slides? A Comparative Study of Multimodal, Caption-Based, and Hybrid Retrieval Techniques" (CIKM 2025, arXiv 2509.15211), Table 1. Query = question (SlideVQA) or spoken-transcript segment (LPM); target = slide image.

| Method | SlideVQA NDCG@10 / R@10 | LPM NDCG@10 / R@10 | Notes |
|---|---|---|---|
| **BM25 on OCR text** (Tesseract / dataset OCR) | 54.3 / 61.6 | 55.9 / 65.1 | 0.01 s/query, ~10 MB index |
| CLIP ViT-L/14-336 zero-shot | 45.3 / 58.4 | 45.4 / 62.1 | 428 M params |
| CLIP ViT-L/14-336 fine-tuned on the task | 49.5 / 62.6 | 53.2 / 69.8 | |
| DSE (Phi-3-vision doc-screenshot embedder), zero-shot | 64.0 / 76.1 | 63.4 / 76.0 | 4 B VLM |
| BM25 on VLM captions (Molmo-7B) | 63.6 / 73.0 | 57.9 / 69.8 | captioner is 7 B |
| BM25 + dense on VLM captions (no reranker) | 68.9 / 81.6 | 66.5 / 79.4 | |
| ColPali v1.3 (visual late interaction) | 82.7 / 89.9 | 66.7 / 80.6 | 3 B VLM, 12.9 GB of multi-vectors for 52k slides |
| ColPali + Jina visual reranker | 86.9 / 92.9 | 73.6 / 84.8 | +11–14 s/query |

Implications for Time Lens:
- **OCR + lexical search is the strongest *cheap* signal on slides** — a plain BM25 over OCR text beats a 428 M-param CLIP-L/14@336 zero-shot (and even fine-tuned). CLIP R@10 is close to BM25's though (58–62 vs 62–65) and the two are complementary => **fuse them (RRF)**; CLIP covers "visual" queries OCR cannot (diagram types, whiteboard, talking head, code-editor look).
- Document-specialised VLM retrievers (ColPali/DSE) are far better (+20–30 NDCG) but are 3–4 B-param models with multi-vector storage — incompatible with "background, low power" per-frame. They are plausible as an **optional offline/idle re-index of unique slides only** (see 5.3).
- Turning each unique slide into text (OCR, or a caption from a small VLM) and using mature text retrieval is "often a more practical solution than direct multimodal encoding" (paper's own conclusion).
- Model sizes in the Notes column (CLIP-L 428 M, DSE ~4 B, ColPali ~3 B, Molmo 7 B) are from memory, not from the paper **[U]**.
- Source: https://arxiv.org/abs/2509.15211

### 5.2 Datasets usable for a sanity check

| Dataset | What | Size | Use for us | Link |
|---|---|---|---|---|
| **LPM** (Lecture Presentations Multimodal, ICCV 2023) | slides cropped from real lecture *videos*, aligned spoken transcript, OCR, figure boxes | 9,031 slides / 334 videos / 187 h / 35 courses **[S]** | closest to our domain (video frames, not PDF exports); transcript->slide and text->figure retrieval | https://github.com/dondongwon/LPMDataset , arXiv 2208.08080 |
| **SlideVQA** (AAAI 2023) | SlideShare decks + questions w/ evidence slides | 2,619 decks, 52k slides, 14.5k QA; test set 2,215 queries **[V via 2509.15211]** | question->slide retrieval; clean renders (not video frames) | https://github.com/nttmdlab-nlp/SlideVQA |
| **LecSD / RealSlide** (arXiv 2506.23605) | lecture slides w/ text queries; CLIP B/32 zero-shot R@1 16 / R@10 44 on 10k-slide LecSD-Test, 45/78 after in-domain fine-tune **[S]** | text->slide retrieval baseline numbers for a small CLIP | https://arxiv.org/abs/2506.23605 |
| LecSlides-370K (ICCV 2025) | 370k slides from 25.5k lectures, OCR/QA/summary tasks **[S]** | too big for a sanity check; possible fine-tuning data | CVF open access (Zhang et al., ICCV 2025) |
| M3AV (ACL 2024, arXiv 2403.14168) | academic lecture videos w/ slide OCR + speech | ASR / slide-script generation; no retrieval task **[S]** | OCR ground truth on real lecture frames (useful for OCR eval) | https://arxiv.org/abs/2403.14168 |
| ViDoRe (v1/v2) | page-image retrieval (some slide-like/"shift project" subsets) | used by MIEB "Document Understanding" | compare against published numbers in §1.1 | https://huggingface.co/vidore |

Suggested sanity check: take ~500 LPM slides + their transcript sentences (and/or 500 SlideVQA test queries restricted to a 2–5k slide pool), compute R@1/R@10 for (a) OCR-BM25, (b) each candidate image encoder at each resolution/letterbox policy, (c) RRF fusion. This directly answers the "does 384/NaFlex matter" question on our kind of data in an hour of compute. Note the fine-tuning result above (CLIP B/32 R@1 16 -> 45 after in-domain fine-tuning) says a light slide-domain fine-tune of the small encoder is a big lever later.

### 5.3 Better-than-CLIP approaches, and whether they fit
- **Late-interaction document retrievers** (ColPali -> ColQwen2 -> small variants such as ColSmolVLM-256M/500M, ColFlor ~174 M, ColModernVBERT ~250 M) are SOTA for slide/page retrieval. Small variants exist but: multi-vector storage (hundreds of 128-d vectors per frame), need MaxSim search, and I did not verify their ViDoRe numbers or Apple-silicon latency today **[U — names/sizes from memory]**. Reasonable as a v2 "deep index" over de-duplicated slides when on AC power.
- **Caption-then-text-retrieve** with a small local VLM is the other route; quality in the paper came from 7–27 B captioners, so not transferable to a background budget **[U]**.
- **Talking-head vs slide classification**: no need for a dedicated classifier — zero-shot prompts with the same image embedding ("a presentation slide", "a person talking to the camera", "a whiteboard / blackboard", "a code editor or terminal") give a frame-type tag for free, and OCR line count / text-area fraction is a strong second feature. Use the tag to (a) skip OCR on talking-head frames and (b) down-weight talking-head frames at query time.
- **ASR transcript** is the dominant modality in LPM-style retrieval (queries there *are* transcript segments). If captions/transcripts are available from the page (YouTube timedtext), indexing them is likely worth more than any image-model upgrade — out of scope here but should be on the roadmap.

---

## Recommended stack

| Layer | Recommendation | Expected cost (M2 Max) |
|---|---|---|
| Frame intake | sample every 2–5 s at native video resolution (>= 720p when available); stage-A change gate in the extension | < 1 ms per sample |
| Change gate | block-wise blurred diff on 64x36 gray vs last keyframe -> SSIM (160x90) >= 0.90 confirm -> dHash dedup (Hamming <= 4) -> debounce one sample | ~96% of samples dropped on slide lectures |
| OCR (primary) | Apple Vision `VNRecognizeTextRequest`, accurate, revision 3, `usesLanguageCorrection=False`, `recognitionLanguages=["en-US"]`, auto-language off, `minimumTextHeight=0`, compute device Neural Engine; keep line boxes + confidence | ~150 ms per *unique* frame (measured, Low Power Mode); no model download |
| OCR (cross-platform fallback) | RapidOCR on ONNX Runtime, PP-OCRv5 mobile (-> PP-OCRv6 small/tiny when packaged) | ~0.35–1.3 s per image on M-series CPU (vendor numbers) ; 20–80 MB models |
| Text index | SQLite FTS5 (trigram tokenizer) over OCR lines, confusable-normalised | negligible |
| Image-text model (quality default) | **SigLIP 2 B/16 NaFlex** — open_clip `ViT-B-16-SigLIP2-naflex` / `webli` (HF `timm/ViT-B-16-SigLIP2-naflex`), fixed 32x18 patch grid (512x288, 576 tokens) for 16:9; fallback `ViT-B-16-SigLIP2-384` with squash-resize. 768-d, L2-normalised, stored fp16 | image tower 93 M params, 185 MB fp16; est. 30–40 ms on ANE [U]; text tower 282 M params (~565 MB fp16), loaded lazily at query time |
| Image-text model (efficiency tier / current) | **MobileCLIP2-S2** — open_clip `MobileCLIP2-S2` / `dfndr2b`; replace center-crop with squash-256 or native 16:9 288x512 (pick via bake-off); 512-d | image tower 35.7 M params, 71 MB fp16; 3.6 ms on iPhone-class ANE (Apple), ~28 ms/frame on torch-MPS (measured); text tower 63 M / 127 MB fp16, 7 ms/query |
| Runtime | **Core ML mlprogram, fp16, `CPU_AND_NE`, batch 1, static shape**, image tower only in the always-on process, warmed at start; interim: PyTorch MPS fp16 with `model.visual` only + `torch.mps.empty_cache()`; cross-platform: ONNX Runtime | Core ML resident est. ~0.1–0.3 GB without torch [U]; torch-MPS measured ~0.5 GB (image tower only) to 1.7 GB (careless) |
| Precision / quantization | fp16 weights + activations; optional 8-bit palettization of the image tower only after a top-10-overlap check; nothing below 8 bits | — |
| Frame typing | zero-shot prompts on the same embedding (slide / code / whiteboard / talking head) + OCR word count; used to skip OCR and to down-weight talking-head frames | free |
| Query | embed text (lazy text tower) -> cosine over segment vectors; FTS5 over OCR; fuse with reciprocal-rank fusion; return segments with `[t_start, t_end]` | ms |
| Sanity eval | ~500 LPM slides + transcript sentences and/or 500 SlideVQA test queries over a 2–5k slide pool: R@1/R@10 for OCR-BM25, each encoder x preprocessing, and RRF | ~1 h |

Order of work: (1) change gate + segment schema, (2) Vision OCR settings + FTS5, (3) fix preprocessing (no center-crop) on the current MobileCLIP2-S2, (4) run the bake-off, switch to SigLIP 2 B/16 high-res if it wins as the published evidence predicts, (5) Core ML/ANE conversion of the winning image tower.

## Risks / unknowns

1. **No head-to-head on lecture frames.** The case for SigLIP 2 high-res/NaFlex over MobileCLIP2-S2 rests on general retrieval (+5–6 pts COCO/Flickr R@1), SigLIP 2's own text-rich table, and SigLIP v1's resolution scaling on ViDoRe in MIEB. There are no MobileCLIP/MobileCLIP2 or PE-Core-S numbers on any text-rich benchmark, and no SigLIP 2 rows in the MIEB tables I extracted. The bake-off is required before committing.
2. **ANE placement is unverified** for both candidates on this Mac (coremltools not installed; nothing converted). A stock ViT-B/16 at 576 tokens may partly fall back to GPU/CPU; NaFlex needs a fixed grid to be exportable; MobileCLIP2 has no official Core ML package (only v1 does). Core ML resident memory and latency figures above are estimates.
3. **ANE energy numbers come from one 2026 third-party preprint** (arXiv 2606.22283) with an unnamed GPU baseline; treat the 10x as "several-fold", and measure with `powermetrics` on our own model.
4. **My local timings were taken on battery in Low Power Mode with other load** (MPS batch-16 was 140 ms vs the 65 ms measured earlier; OCR 150–220 ms vs the ~340 ms measured earlier, likely first-call/conditions). Relative comparisons hold; absolutes will move.
5. **OCR and preprocessing experiments are n = 1 synthetic slide.** Real lecture frames (compression, camera-shot slides, handwriting, dark themes, math) will behave differently; Vision's weakness on isolated single glyphs is confirmed but its handwriting/whiteboard and formula performance was not tested.
6. **fp16 can overflow to NaN** on out-of-range inputs (seen with `randn` on MPS); real images were fine, but guard with a finiteness check, and re-validate after Core ML conversion.
7. **Licensing**: MobileCLIP/MobileCLIP2 weights carry the `apple-amlr` licence tag (terms not re-read today); SigLIP 2 and PE-Core are Apache-2.0. Matters if the tool is ever distributed.
8. **SigLIP 2 text tower is large** (282 M params, 256k-vocab embedding table); lazy loading keeps it out of the background footprint but first-query latency will include a load (cold ~1–2 s est. [U]).
9. **Private APIs**: `VNRecognizeDocumentsRequest` and `VKCImageAnalyzer` work from pyobjc today but are undocumented; do not depend on them. The public Swift `RecognizeDocumentsRequest` needs a Swift helper.
10. **Change-detector thresholds are starting points**, not literature values (except SSIM ~0.85). Picture-in-picture speakers, slide builds, animations and live coding need tuning on real videos; a too-loose gate silently drops content, so log gate decisions during testing.
11. **PP-OCRv6 availability in RapidOCR** and CoreML-EP acceleration for PP-OCR models were not verified; PP-OCR accuracy numbers are from the vendor's in-house benchmark.
12. **Items taken from search summaries only [S]** (not re-read in the primary source): MDPI SSIM 0.85 details, SliTraNet specifics, LPM/LecSD statistics, quantization cosine figures, mlx-embeddings status, watchdog OCR comparison, PP-OCRv5 file sizes, jina-clip-v2 sizes.
13. Not investigated: TULIP, docTR, small late-interaction retrievers (ColSmol/ColFlor/ColModernVBERT) on Apple silicon, small VLM OCR latency, transcript/ASR indexing (likely the highest-value extra signal for lecture search).
14. Housekeeping: `~/.cache/huggingface/hub/models--timm--ViT-B-16-SigLIP2-256` holds ~415 MB of blobs but an empty snapshot directory (interrupted or in-flight download) — open_clip will re-download on first use.

## Sources

- MIEB: https://arxiv.org/abs/2504.10471
- SigLIP 2: https://arxiv.org/abs/2502.14786 (HTML v1 tables)
- MobileCLIP2: https://arxiv.org/abs/2508.20691 ; https://github.com/apple/ml-mobileclip ; https://huggingface.co/apple/MobileCLIP2-S2 ; https://huggingface.co/apple/coreml-mobileclip
- Perception Encoder: https://github.com/facebookresearch/perception_models/blob/main/apps/pe/README.md ; https://arxiv.org/abs/2504.13181
- jina-clip-v2: https://arxiv.org/abs/2412.08802
- ANE: https://arxiv.org/abs/2606.22283 ; https://arxiv.org/abs/2611.19101
- Core ML SigLIP 2 conversions: https://huggingface.co/batmac/ViT-B-16-SigLIP2-Image-CoreML ; https://huggingface.co/hackerker-roylo/siglip2-base-image-8bit-coreml ; https://github.com/john-rocky/CoreML-Models/blob/master/docs/coreml_conversion_notes.md
- Quantization and retrieval: https://arxiv.org/abs/2609.24322 ; https://arxiv.org/abs/2605.26415
- MLX: https://huggingface.co/mlx-community/siglip2-base-patch16-224-8bit ; https://github.com/jundot/omlx/issues/4850
- Apple Vision / wrappers: https://github.com/straussmaximilian/ocrmac ; https://github.com/mkyt/ocrmypdf-AppleOCR ; https://github.com/ragaeeb/macOCR ; https://dev.to/nivdvir/building-a-real-time-screen-reader-on-macos-that-actually-works-471 ; https://github.com/tomcardoso/watchdog/pull/829
- PP-OCR: https://arxiv.org/abs/2606.13108 (v6) ; https://arxiv.org/abs/2603.24373 (v5) ; https://paddleocr.dev/models
- Slide transitions: https://arxiv.org/abs/2202.03540 ; https://www.mdpi.com/1999-4893/19/2/110 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC10236396/
- Slide / lecture retrieval: https://arxiv.org/abs/2509.15211 ; https://github.com/dondongwon/LPMDataset ; https://arxiv.org/abs/2208.08080 ; https://arxiv.org/abs/2506.23605 ; https://arxiv.org/abs/2403.14168
