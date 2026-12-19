# Targeted rerun after audit fixes (Qwen3-8B, WikiText-2 test, bf16, 2048/1024)

Colab L4, 2026-12-19. Raw log: `run_v2.log`. Code: matched `hq_scalar` rotations, TQ RMS scale by default.

| run | slice | PPL |
|---|---|---:|
| hq_scalar matched, 2-bit K3/V1 | full 299,078 | 19.0286 |
| tq RMS scale, dense Haar, 2-bit | full 299,078 | 53.3470 |
| tq RMS scale, randomized Hadamard, 2-bit | full 299,078 | 21.5490 |
| hq_scalar matched, 3-bit K4/V2 | full 299,078 | 9.1484 |
| hq 2-bit K3/V1, rotation seed 10 | full 299,078 | 17.5006 |
| hq 2-bit, layer 2 kept bf16 | first 32,768 | 17.2907 |
| hq 2-bit, layers 0-1 kept bf16 | first 32,768 | 10.5030 |
| hq 2-bit, layers 0-2 kept bf16 | first 32,768 | 10.4524 |

Reference on the same 32,768 tokens (earlier run): FullKV 8.4381, 2-bit HQ all layers quantized 18.7568, layer 0 kept bf16 10.6603.
