# HayateQuant reproduction (Level 1, PyTorch)

**Unofficial Level-1 PyTorch reproduction** of *HayateQuant: More Geometry per Bit with Folded Rotations for KV Cache Quantization* (ICLR 2027 submission; listed as accepted on the potentialpaper mirror).

- Paper: [OpenReview forum XBZnOHUDxC](https://openreview.net/forum?id=XBZnOHUDxC) · [PDF](https://openreview.net/pdf?id=XBZnOHUDxC)
- The submission PDF is anonymous ("Anonymous authors, Paper under double-blind review"). Secondary coverage (a Japanese summary on note.com) attributes the paper to Yuma Ichikawa (Fujitsu). That attribution is not printed in the PDF used here.
- This repository does not redistribute the paper. Please read it on OpenReview.

> **Status**
> - Level 1: the codec is implemented in PyTorch as fake quantization, which is enough to measure quality and distortion. Those are verified below.
> - Level 2 (planned): packed storage and Triton/CUDA kernels for decode throughput.
> - **The Qwen3-8B WikiText-2 numbers on a Colab GPU are pending.** All model numbers below are from **Qwen3-0.6B on CPU**, which is not one of the paper's seven models.

## What the paper proposes

HayateQuant (HQ) compresses the KV cache. It keeps TurboQuant's (TQ) data-free recipe of a random rotation, normalization, a fixed codebook and one fp16 scale per vector, but replaces per-coordinate scalar quantization with **joint codebooks on short blocks of b = 2 coordinates**, at the same code length.

| Component | Specification (submission PDF) |
|---|---|
| Normalization | y = Wx, s0 = ‖x‖/√d, z = y/s0 (Sec. 2) |
| Storage | Code indices plus one signed fp16 scale per role vector. R_KV = β̄ + 16/d, i.e. 2.125 / 3.125 / 4.125 bits (Eq. 2). For d = 128 this is 68 / 100 / 132 bytes per head per token (K+V), vs 512 for bf16 FullKV |
| Block codebook | b = 2, K = 2^(bβ) codewords. Fit by Lloyd iterations on synthetic projected-sphere samples, with multiple restarts (Sec. 3.1) |
| Folded rotation | W0 = bdiag(Q₁..Q_{d/b}) H_d D_σ / √d, materialized as one dense matrix (Eq. 6). **Recipe:** a role uses dense Haar at ≤ 2 code bits/coordinate and the folded hybrid above that (Sec. 4.1) |
| Candidate search | A grid over [−L, L]^b with G^b cells. Each cell stores its τ nearest codewords. Clipping affects only the address, and ties go to the smallest index (Sec. 3.2, App. B.4) |
| Scales | Keys: norm-correcting s = ‖y‖/‖ĉ‖. Values: least squares, then one reassignment and a refit (Eq. 8, App. A.3) |
| Bit split (fixed HQ) | 2 bits: K3/V1 · 3 bits: K4/V2 · 4 bits: K5/V3 (Table 5) |
| Evaluation | Full WikiText-2 raw test, bf16, 2048-token windows, stride 1024 (Sec. 4.1) |

### Choices made where the submission PDF is silent

| Item | Choice in this repo | Source |
|---|---|---|
| Candidate grid G, range L, shortlist τ | 256, 5.0, 2 | Authors' rebuttal (OpenReview discussion), not the submission PDF |
| Lloyd samples / restarts / seed | max(20,000, 300·K) / 4 / fixed | Not specified. Codebooks are cached in `codebooks/` (88 KB) |
| Numerical tolerance ε (App. A.3) | 1e-6 | Not specified |
| Rotation seeds | 0 for keys, 1 for values | Not specified |
| TQ reference | Dense Haar, balanced bits, least-squares scale on K and V | TQ's scale rule is not stated in the HQ paper |
| Matched scalar control `hq_scalar` | b = 1 with HQ's K/V split and NC/LS scales | Rebuttal's component control |
| Revised manuscript (Appendix D, Nov 2026) | Not used | OpenReview returned HTTP 403 to our download attempts |

Not implemented: Adaptive HQ (Sec. 3.5) and packed serving kernels.

## Results (measured locally, CPU)

### 1. Candidate-table search vs exhaustive search
200,000 synthetic projected-sphere blocks, b = 2, 256×256 grid, τ = 2 (`results/candidate_search.md`).

| bits per 2-D code | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| index match rate | 99.994% | 99.987% | 99.908% | 99.573% | 97.944% |
| excess distortion | 0.0002% | 0.0004% | 0.0064% | 0.0632% | 0.4731% |

The deployed 3-bit K4/V2 setting uses 8-bit and 4-bit block codes. The rebuttal reports FP32 shortlist coverage of 99.545% (8-bit) and 99.974% (4-bit). Our 8-bit match rate of 99.573% is close, but it is measured on synthetic blocks with our own codebooks.

### 2. Reconstruction distortion on real KV tensors
Qwen3-0.6B, layers 0, 1, 14 and 27, 2,048 WikiText-2 tokens, 65,536 vectors per role. The metric is relative MSE ‖x̂−x‖²/‖x‖² (`results/distortion.md`).

| avg bits | codec | K/V bits | key relMSE | value relMSE |
|---|---|---|---|---|
| 2 | HQ K3/V1 | 3/1 | 0.02516 | 0.36197 |
| 2 | HQ balanced | 2/2 | 0.10032 | 0.10741 |
| 2 | TQ | 2/2 | 0.09770 | 0.11549 |
| 3 | HQ K4/V2 (candidate) | 4/2 | 0.00629 | 0.10741 |
| 3 | HQ K4/V2 (exhaustive) | 4/2 | 0.00628 | 0.10741 |
| 3 | HQ balanced | 3/3 | 0.02515 | 0.02911 |
| 3 | matched scalar K4/V2 | 4/2 | 0.00696 | 0.11549 |
| 3 | TQ | 3/3 | 0.02959 | 0.03337 |
| 4 | HQ K5/V3 | 5/3 | 0.00160 | 0.02912 |
| 4 | HQ balanced | 4/4 | 0.00628 | 0.00764 |
| 4 | TQ | 4/4 | 0.00786 | 0.00915 |

On Gaussian and heavy-tailed synthetic data, the joint b = 2 codebook has lower distortion than the matched scalar control at 2, 3 and 4 bits.

### 3. WikiText-2 PPL, Qwen3-0.6B (first 8,192 test tokens, fp32, CPU, 2048/1024 windows)

All layers quantized (`--fp16-first-layers 0`, `results/ppl_qwen3_0.6B_wikitext2_8192tok.md`):

| method | 2 bits | 3 bits | 4 bits |
|---|---|---|---|
| FullKV (21.4438) | 21.4438 | 21.4438 | 21.4438 |
| TQ scalar | 13313.0552 | 4072.2300 | 339.0270 |
| HQ scalar control (key-heavy) | 9896.1974 | 427.0817 | 26.5442 |
| HQ (key-heavy) | 7324.0968 | 381.2050 | 24.8550 |

Layer 0 kept uncompressed (`--fp16-first-layers 1`, `results/ppl_qwen3_0.6B_wikitext2_8192tok_fp1.md`):

| method | 2 bits | 3 bits | 4 bits |
|---|---|---|---|
| FullKV (21.4438) | 21.4438 | 21.4438 | 21.4438 |
| TQ scalar | 924.8596 | 168.3011 | 25.7764 |
| HQ scalar control (key-heavy) | 190.0185 | 26.3533 | 22.2011 |
| HQ (key-heavy) | 158.3286 | 25.7156 | 22.3897 |

Keeping layer 0 uncompressed raises the effective stored rate, averaged over the 28 layers, from 2.125 / 3.125 / 4.125 to 2.621 / 3.585 / 4.549 bits per coordinate.

Observations:
- HQ beats TQ at every rate in both settings.
- With layer 0 uncompressed, 3-bit HQ drops from 381.21 to 25.72.
- At 4 bits with layer 0 uncompressed, the scalar control (22.2011) is slightly below HQ (22.3897). The gap is small, and this is a single small model.
- 2-bit PPL stays poor even with layer 0 uncompressed.

### 4. Layer-0 finding
On Qwen3-0.6B, most of the low-bit damage comes from **layer 0**. In a diagnostic on one 1,024-token window (FullKV PPL 12.874, `results/diag_fast.json`):

| case (3-bit) | TQ | HQ |
|---|---|---|
| all layers quantized | 2232.78 | 102.004 |
| only layer 0 quantized | 476.995 | 39.327 |
| only layer 1 quantized | 13.651 | 13.026 |
| layer 0 kept full precision | 67.292 | 15.918 |
| first 2 layers kept full precision | 46.146 | 14.728 |

Quantizing only any single layer from 1 to 27 gives a PPL between 12.84 and 16.81. Layer-0 keys are extremely outlier-heavy: the top 3 of 128 channels hold about 99% of the key energy.

The submission PDF does not keep any layer in full precision. The authors' rebuttal introduces "first-layer protection" only as a remedy for the R1-distill models. `--fp16-first-layers N` is therefore an **extra diagnostic option, not part of the paper's fixed HQ recipe**. It raises the effective bit rate, which the reports show.

## Reproduce

Tests (no model download):
```bash
pip install -r requirements.txt
python -m pytest -q test_hayatequant.py
```

Distortion and candidate search:
```bash
python bench_candidate.py
python bench_distortion.py --model Qwen/Qwen3-0.6B
```

PPL on CPU with a small model:
```bash
python eval_ppl.py --model Qwen/Qwen3-0.6B --max-tokens 8192 --dtype float32 --out results/ppl_qwen3_0.6B
python eval_ppl.py --model Qwen/Qwen3-0.6B --max-tokens 8192 --dtype float32 --fp16-first-layers 1 --out results/ppl_qwen3_0.6B_fp1
```

**Qwen3-8B on Colab (A100 / G4), one line:**
```bash
git clone https://github.com/quangtuyen88/hayatequant-repro && cd hayatequant-repro && pip install -q -r requirements.txt && python run_colab_qwen3_8b.py
```
For a quicker run add `--max-tokens 32768`. For the layer-0 variant add `--fp16-first-layers 1`. The runner checks imports before downloading weights and writes `results/ppl_Qwen3-8B_wikitext2*.{json,md}`. Download `results/` before the Colab VM shuts down.

## Files
| file | purpose |
|---|---|
| `hayatequant.py` | Rotations, codebooks, candidate table, codecs, HF cache wrappers (`HayateQuantCache`, `HayateQuantScalarCache`, `TurboQuantCache`, `FullKVCache`) |
| `test_hayatequant.py` | Unit tests: orthogonality, bit budget, scales, candidate vs exhaustive search, distortion, cache forward, `fp16_first_layers` |
| `bench_candidate.py` | Candidate-search match rate |
| `bench_distortion.py` | Distortion on synthetic and real KV |
| `eval_ppl.py` | WikiText-2 / C4 PPL and logical KV memory. Checks imports before downloading weights |
| `run_colab_qwen3_8b.py` | Colab runner for Qwen3-8B |
| `diag_fast.py` | Per-layer sensitivity diagnostic |
| `results/` | Measured JSON/MD reports |
| `codebooks/` | Cached synthetic codebooks (d = 128 and d = 64) |

## License
Code: MIT. The paper remains the authors' work; cite it via OpenReview.
