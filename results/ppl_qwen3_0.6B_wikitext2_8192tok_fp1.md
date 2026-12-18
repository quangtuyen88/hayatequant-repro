# HayateQuant Level-1 PPL benchmark

`{"model": "Qwen/Qwen3-0.6B", "dataset": "wikitext2", "seq_len": 2048, "stride": 1024, "tokens": 8192, "dtype": "float32", "device": "cpu", "head_dim": 128, "fp16_first_layers": 1, "torch": "2.15.0+cpu", "gpu": null}`

| method | avg bits | FP layers | PPL | vs FullKV | effective bits/coord | effective bytes/head/token | seconds |
|---|---|---|---|---|---|---|---|
| full | 16 | 0 | 21.4438 | +0.00% | 16.000 | 512.00 | 85.9 |
| tq | 2 | 1 | 924.8596 | +4212.95% | 2.621 | 83.86 | 43.5 |
| tq | 3 | 1 | 168.3011 | +684.85% | 3.585 | 114.71 | 44.2 |
| tq | 4 | 1 | 25.7764 | +20.20% | 4.549 | 145.57 | 145.3 |
| hq_scalar | 2 | 1 | 190.0185 | +786.12% | 2.621 | 83.86 | 39.2 |
| hq_scalar | 3 | 1 | 26.3533 | +22.89% | 3.585 | 114.71 | 39.8 |
| hq_scalar | 4 | 1 | 22.2011 | +3.53% | 4.549 | 145.57 | 138.5 |
| hq | 2 | 1 | 158.3286 | +638.34% | 2.621 | 83.86 | 42.1 |
| hq | 3 | 1 | 25.7156 | +19.92% | 3.585 | 114.71 | 40.3 |
| hq | 4 | 1 | 22.3897 | +4.41% | 4.549 | 145.57 | 78.5 |
