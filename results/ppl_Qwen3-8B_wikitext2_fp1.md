# HayateQuant Level-1 PPL benchmark

`{"model": "Qwen/Qwen3-8B", "dataset": "wikitext2", "seq_len": 2048, "stride": 1024, "tokens": 32768, "dtype": "bfloat16", "device": "cuda", "head_dim": 128, "fp16_first_layers": 1, "torch": "2.14.1+cu130", "gpu": "NVIDIA L4"}`

| method | avg bits | FP layers | PPL | vs FullKV | effective bits/coord | effective bytes/head/token | seconds |
|---|---|---|---|---|---|---|---|
| full | 16 | 0 | 8.4381 | +0.00% | 16.000 | 512.00 | 22.6 |
| tq | 2 | 1 | 10.6795 | +26.56% | 2.510 | 80.33 | 53.4 |
| tq | 3 | 1 | 8.7025 | +3.13% | 3.483 | 111.44 | 54.0 |
| tq | 4 | 1 | 8.4936 | +0.66% | 4.455 | 142.56 | 49.9 |
| hq_scalar | 2 | 1 | 11.0893 | +31.42% | 2.510 | 80.33 | 45.0 |
| hq_scalar | 3 | 1 | 8.5194 | +0.96% | 3.483 | 111.44 | 42.6 |
| hq_scalar | 4 | 1 | 8.4561 | +0.21% | 4.455 | 142.56 | 44.7 |
| hq | 2 | 1 | 10.6603 | +26.33% | 2.510 | 80.33 | 54.9 |
| hq | 3 | 1 | 8.5445 | +1.26% | 3.483 | 111.44 | 57.9 |
| hq | 4 | 1 | 8.4444 | +0.07% | 4.455 | 142.56 | 82.6 |
