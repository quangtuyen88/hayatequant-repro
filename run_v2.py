#!/usr/bin/env python3
"""Targeted rerun after the 2026-12-19 audit fixes (Qwen3-8B, WikiText-2 test, bf16, 2048/1024)."""
import json, os, sys, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for m in ("torch", "transformers", "datasets", "hayatequant"):
    __import__(m)
import torch
print("[check] imports OK", torch.__version__, torch.cuda.get_device_name(0), flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
import eval_ppl as ep
import hayatequant as hq

MODEL = "Qwen/Qwen3-8B"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2")
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
head_dim = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
ids_full = tok(ep.load_text("wikitext2"), return_tensors="pt").input_ids
print("[data] tokens", ids_full.shape[1], "head_dim", head_dim, flush=True)
HQC, SQC, TQC, FKC = hq.make_caches()

def run(name, factory, ids, meta):
    t = time.time()
    ppl, scored = ep.perplexity(model, ids, 2048, 1024, "cuda", factory)
    row = dict(meta, name=name, ppl=ppl, scored_tokens=scored, tokens=int(ids.shape[1]), seconds=round(time.time() - t, 1))
    print("[result]", json.dumps(row), flush=True)
    json.dump(row, open(os.path.join(OUT, name + ".json"), "w"), indent=2)
    return row

rows = []
jobs = [
  ("full_hq_scalar_matched_2bit", lambda: SQC(avg_bits=2, head_dim=head_dim), {"method": "hq_scalar_matched", "bits": 2, "split": "K3/V1"}),
  ("full_tq_rms_haar_2bit", lambda: TQC(avg_bits=2, head_dim=head_dim, tq_scale="rms", rotation="haar"), {"method": "tq", "bits": 2, "tq_scale": "rms", "rotation": "haar"}),
  ("full_tq_rms_randhad_2bit", lambda: TQC(avg_bits=2, head_dim=head_dim, tq_scale="rms", rotation="rand_hadamard"), {"method": "tq", "bits": 2, "tq_scale": "rms", "rotation": "rand_hadamard"}),
  ("full_hq_scalar_matched_3bit", lambda: SQC(avg_bits=3, head_dim=head_dim), {"method": "hq_scalar_matched", "bits": 3, "split": "K4/V2"}),
  ("full_hq_2bit_seed10", lambda: HQC(avg_bits=2, head_dim=head_dim, seed=10), {"method": "hq", "bits": 2, "seed": 10}),
]
for name, f, meta in jobs:
    rows.append(run(name, f, ids_full, dict(meta, slice="full")))
    json.dump(rows, open(os.path.join(OUT, "summary_v2.json"), "w"), indent=2)

ids32 = ids_full[:, :32768]
for skip in ([2], [0, 1], [0, 1, 2]):
    tag = "".join(map(str, skip))
    rows.append(run(f"tok32768_hq_2bit_skip{tag}", lambda s=tuple(skip): HQC(avg_bits=2, head_dim=head_dim, fp16_layers=s),
                    ids32, {"method": "hq", "bits": 2, "split": "K3/V1", "fp16_layers": skip, "slice": "first 32768"}))
    json.dump(rows, open(os.path.join(OUT, "summary_v2.json"), "w"), indent=2)
# real-KV distortion on Qwen3-8B (Hub id), bf16
rc = subprocess.call([sys.executable, "bench_distortion.py", "--model", MODEL, "--out", os.path.join(OUT, "distortion_Qwen3-8B_real")][:])
print("[distortion] rc", rc, flush=True)
print("[done]", flush=True)
