# HayateQuant Level-1 PPL benchmark

`{"model": "Qwen/Qwen3-8B", "dataset": "wikitext2", "seq_len": 2048, "stride": 1024, "tokens": 32768, "dtype": "bfloat16", "device": "cuda", "head_dim": 128, "fp16_first_layers": 1, "torch": "2.14.1+cu130", "gpu": "NVIDIA L4"}`

| method | avg bits | FP layers | PPL | vs FullKV | effective bits/coord | effective bytes/head/token | seconds |
|---|---|---|---|---|---|---|---|
| hq | 3 | 1 | 8.6984 | - | 3.483 | 111.44 | 55.6 |
