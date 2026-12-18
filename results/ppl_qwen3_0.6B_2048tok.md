# HayateQuant Level-1 PPL benchmark

`{"model": "Qwen/Qwen3-0.6B", "dataset": "wikitext2", "seq_len": 2048, "stride": 1024, "tokens": 2048, "dtype": "float32", "device": "cpu", "head_dim": 128, "torch": "2.15.0+cpu", "gpu": null}`

| method | avg bits | PPL | vs FullKV | stored bits/coord | bytes/head/token | seconds |
|---|---|---|---|---|---|---|
| full | 16 | 14.1853 | +0.00% | 16.000 | 512 | 4.3 |
| tq | 3 | 2785.1484 | +19534.11% | 3.125 | 100.0 | 8.0 |
| tq | 4 | 178.8535 | +1160.84% | 4.125 | 132.0 | 8.8 |
| hq_scalar | 3 | 184.7051 | +1202.09% | 3.125 | 100.0 | 6.5 |
| hq_scalar | 4 | 17.9465 | +26.52% | 4.125 | 132.0 | 7.6 |
| hq | 3 | 181.7202 | +1181.05% | 3.125 | 100.0 | 6.7 |
| hq | 4 | 16.2479 | +14.54% | 4.125 | 132.0 | 7.3 |
