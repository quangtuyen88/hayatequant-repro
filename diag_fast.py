#!/usr/bin/env python3
"""Fast diagnostic on ONE 1024-token WikiText-2 window (CPU): per-layer sensitivity and first-layer protection."""
import json, math, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hayatequant as hq
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).eval()
ids = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]), return_tensors="pt").input_ids[:, :1024]
HQC, SQC, TQC, FKC = hq.make_caches()
def ppl(c):
    with torch.no_grad():
        return round(math.exp(float(model(ids, labels=ids, past_key_values=c, use_cache=True).loss)), 3)
rows = []
def rec(**kw):
    rows.append(kw); print(kw, flush=True)
rec(case="full", ppl=ppl(FKC()))
for bits in (3, 4):
    rec(case="tq", bits=bits, ppl=ppl(TQC(avg_bits=bits)))
    rec(case="hq_key_heavy", bits=bits, ppl=ppl(HQC(avg_bits=bits)))
# quantize ONLY one layer, everything else full precision (3-bit)
for li in range(model.config.num_hidden_layers):
    out = {"case": "only_layer_quantized", "layer": li}
    for name, mk in (("tq3", lambda: TQC(avg_bits=3)), ("hq3", lambda: HQC(avg_bits=3))):
        c = mk()
        model(ids[:, :1], past_key_values=c, use_cache=True)
        c.reset()
        for lj in range(model.config.num_hidden_layers):
            if lj != li:
                c.layers[lj].codec = None
        out[name] = ppl(c)
    rec(**out)
# protect first N layers (full precision), rest quantized
for n in (1, 2):
    for bits in (3, 4):
        out = {"case": f"first_{n}_layers_fp", "bits": bits}
        for name, mk in (("tq", lambda: TQC(avg_bits=bits)), ("hq", lambda: HQC(avg_bits=bits))):
            c = mk()
            model(ids[:, :1], past_key_values=c, use_cache=True)
            c.reset()
            for lj in range(n):
                c.layers[lj].codec = None
            out[name] = ppl(c)
        rec(**out)
json.dump({"model": "Qwen/Qwen3-0.6B", "window_tokens": 1024, "rows": rows}, open("results/diag_fast.json", "w"), indent=2)
