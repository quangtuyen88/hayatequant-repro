# HayateQuant Level-1 PPL benchmark

`{"model": "Qwen/Qwen3-8B", "dataset": "wikitext2", "seq_len": 2048, "stride": 1024, "tokens": 299078, "dtype": "bfloat16", "device": "cuda", "head_dim": 128, "fp16_first_layers": 0, "torch": "2.14.1+cu130", "gpu": "NVIDIA L4"}`

| method | avg bits | FP layers | PPL | vs FullKV | effective bits/coord | effective bytes/head/token | seconds |
|---|---|---|---|---|---|---|---|
| full | 16 | 0 | 8.6885 | +0.00% | 16.000 | 512.00 | 216.2 |
| tq | 2 | 0 | 51.0153 | +487.16% | 2.125 | 68.00 | 519.8 |
| tq | 3 | 0 | 9.7642 | +12.38% | 3.125 | 100.00 | 525.6 |
| tq | 4 | 0 | 8.8215 | +1.53% | 4.125 | 132.00 | 491.1 |
| hq_scalar | 2 | 0 | 14.8628 | +71.06% | 2.125 | 68.00 | 437.0 |
| hq_scalar | 3 | 0 | 9.0707 | +4.40% | 3.125 | 100.00 | 412.7 |
| hq_scalar | 4 | 0 | 8.6972 | +0.10% | 4.125 | 132.00 | 431.4 |
| hq | 2 | 0 | 19.5290 | +124.77% | 2.125 | 68.00 | 524.1 |
| hq | 3 | 0 | 8.9876 | +3.44% | 3.125 | 100.00 | 552.5 |
| hq | 4 | 0 | 8.6892 | +0.01% | 4.125 | 132.00 | 774.6 |
