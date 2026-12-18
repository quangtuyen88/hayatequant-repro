# HayateQuant Level-1 PPL benchmark

`{"model": "Qwen/Qwen3-0.6B", "dataset": "wikitext2", "seq_len": 2048, "stride": 1024, "tokens": 4096, "dtype": "float32", "device": "cpu", "head_dim": 128, "torch": "2.15.0+cpu", "gpu": null}`

| method | avg bits | PPL | vs FullKV | stored bits/coord | bytes/head/token | seconds |
|---|---|---|---|---|---|---|
| full | 16 | 17.8612 | +0.00% | 16.000 | 512 | 17.7 |
