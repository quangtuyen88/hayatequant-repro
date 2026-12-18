# HayateQuant Level-1 PPL benchmark

`{"model": "Qwen/Qwen3-8B", "dataset": "wikitext2", "seq_len": 2048, "stride": 1024, "tokens": 32768, "dtype": "bfloat16", "device": "cuda", "head_dim": 128, "fp16_first_layers": 0, "torch": "2.14.1+cu130", "gpu": "NVIDIA L4"}`

| method | avg bits | FP layers | PPL | vs FullKV | effective bits/coord | effective bytes/head/token | seconds |
|---|---|---|---|---|---|---|---|
| full | 16 | 0 | 8.4381 | +0.00% | 16.000 | 512.00 | 23.1 |
| tq | 2 | 0 | 45.6854 | +441.42% | 2.125 | 68.00 | 54.8 |
| tq | 3 | 0 | 9.5616 | +13.31% | 3.125 | 100.00 | 55.4 |
| tq | 4 | 0 | 8.5874 | +1.77% | 4.125 | 132.00 | 51.6 |
| hq_scalar | 2 | 0 | 14.6931 | +74.13% | 2.125 | 68.00 | 46.0 |
| hq_scalar | 3 | 0 | 8.8664 | +5.08% | 3.125 | 100.00 | 43.2 |
| hq_scalar | 4 | 0 | 8.4304 | -0.09% | 4.125 | 132.00 | 45.6 |
| hq | 2 | 0 | 18.7568 | +122.29% | 2.125 | 68.00 | 55.8 |
| hq | 3 | 0 | 8.7134 | +3.26% | 3.125 | 100.00 | 59.1 |
| hq | 4 | 0 | 8.4420 | +0.05% | 4.125 | 132.00 | 83.7 |
