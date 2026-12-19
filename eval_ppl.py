#!/usr/bin/env python3
"""WikiText-2 / C4 perplexity + logical KV-memory benchmark:
FullKV vs scalar TurboQuant-style reference vs HayateQuant (and the matched scalar control).

Protocol follows the paper Section 4.1: complete WikiText-2 raw test split, 2048-token windows,
stride 1024; only tokens not in the previous window's context are scored.

Required imports are checked BEFORE any model weights are downloaded.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time

REQUIRED = ["torch", "transformers", "datasets", "accelerate"]


def check_imports():
    missing = []
    for m in REQUIRED:
        try:
            importlib.import_module(m)
        except Exception as e:  # noqa: BLE001
            missing.append(f"{m}: {type(e).__name__}: {e}")
    if missing:
        sys.stderr.write("Missing/broken required imports (no model downloaded):\n  " + "\n  ".join(missing) + "\n")
        sys.exit(2)
    print("[check] imports OK: " + ", ".join(REQUIRED), flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "c4"])
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--stride", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=0, help="truncate the token stream (0 = full split)")
    p.add_argument("--bits", default="2,3,4", help="average code bits, comma list")
    p.add_argument("--methods", default="full,tq,hq_scalar,hq", help="comma list of full,tq,hq_scalar,hq")
    p.add_argument("--hq-split", default="key_heavy", choices=["key_heavy", "balanced"])
    p.add_argument("--search", default="candidate", choices=["candidate", "exhaustive"])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tq-scale", default="rms", choices=["rms", "ls"],
                   help="TQ scale: rms = s = fp16(s0) (paper Sec. 2, default); ls = earlier LS + reassignment reference")
    p.add_argument("--tq-rotation", default="haar", choices=["haar", "rand_hadamard"])
    p.add_argument("--out", default="results/ppl_results")
    p.add_argument("--fp16-first-layers", type=int, default=0,
                   help="keep the first N layers' KV cache uncompressed (0 = quantize all layers)")
    p.add_argument("--fp16-layers", default="",
                   help="comma list of layer indices kept uncompressed, e.g. 2 or 0,1 (diagnostic)")
    p.add_argument("--check-only", action="store_true")
    return p.parse_args()


def load_text(dataset):
    from datasets import load_dataset
    if dataset == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        return "\n\n".join(ds["text"])
    ds = load_dataset("allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation")
    return "\n\n".join(ds["text"][:2000])


def make_cache(method, bits, head_dim, args):
    import hayatequant as hq
    HQC, SQC, TQC, FKC = hq.make_caches()
    if method == "full":
        return FKC()
    n_fp = getattr(args, "fp16_first_layers", 0)
    SKIP = tuple(int(x) for x in getattr(args, "fp16_layers", "").split(",") if x.strip() != "")
    if method == "tq":
        return TQC(avg_bits=bits, head_dim=head_dim, seed=args.seed, fp16_first_layers=n_fp, fp16_layers=SKIP,
                   tq_scale=args.tq_scale, rotation=args.tq_rotation)
    if method == "hq_scalar":
        return SQC(avg_bits=bits, head_dim=head_dim, split=args.hq_split, seed=args.seed, fp16_first_layers=n_fp, fp16_layers=SKIP)
    if method == "hq":
        return HQC(avg_bits=bits, head_dim=head_dim, split=args.hq_split, search=args.search, seed=args.seed,
                   fp16_first_layers=n_fp, fp16_layers=SKIP)
    raise ValueError(method)


def perplexity(model, ids, seq_len, stride, device, cache_factory):
    import torch
    n = ids.shape[1]
    nll_sum, n_scored, prev_end = 0.0, 0, 0
    for begin in range(0, n, stride):
        end = min(begin + seq_len, n)
        trg_len = end - prev_end
        window = ids[:, begin:end].to(device)
        target = window.clone()
        target[:, :-trg_len] = -100
        cache = cache_factory()
        with torch.no_grad():
            out = model(window, past_key_values=cache, labels=target, use_cache=True)
        scored = int((target[:, 1:] != -100).sum())
        nll_sum += float(out.loss) * scored
        n_scored += scored
        prev_end = end
        if end == n:
            break
    return math.exp(nll_sum / n_scored), n_scored


def kv_memory(model, method, bits, head_dim, fp16_first_layers=0):
    """Logical KV bytes per token across the model (all layers, all KV heads)."""
    import hayatequant as hq
    cfg = model.config
    layers = cfg.num_hidden_layers
    kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    if method == "full":
        per = 2 * head_dim * 2  # K and V, bf16/fp16
        rate = 16.0
    else:
        codec = hq.KVCodec(head_dim, bits, kind=method, split="key_heavy")
        per = codec.logical_bytes_per_token_per_head()
        rate = hq.stored_rate((codec.kbits + codec.vbits) / 2, head_dim)
    n_fp = 0 if method == "full" else min(fp16_first_layers, layers)
    full_per = 2 * head_dim * 2
    eff_per = (n_fp * full_per + (layers - n_fp) * per) / layers  # averaged over layers
    eff_rate = (n_fp * 16.0 + (layers - n_fp) * rate) / layers
    return {"bytes_per_head_token": per, "kv_heads": kv_heads, "layers": layers,
            "fp16_first_layers": n_fp,
            "effective_bytes_per_head_token": eff_per,
            "bytes_per_token_model": (n_fp * full_per + (layers - n_fp) * per) * kv_heads,
            "stored_bits_per_coord": rate, "effective_bits_per_coord": eff_rate}


def main():
    args = parse_args()
    check_imports()
    if args.check_only:
        return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    text = load_text(args.dataset)
    ids = tok(text, return_tensors="pt").input_ids
    if args.max_tokens:
        ids = ids[:, : args.max_tokens]
    print(f"[data] {args.dataset}: {ids.shape[1]} tokens; head_dim={head_dim}; device={device}; dtype={args.dtype}", flush=True)

    bits_list = [int(b) for b in args.bits.split(",")]
    methods = args.methods.split(",")
    rows = []
    for method in methods:
        for bits in ([None] if method == "full" else bits_list):
            t = time.time()
            ppl, scored = perplexity(model, ids, args.seq_len, args.stride, device,
                                     lambda m=method, b=bits: make_cache(m, b, head_dim, args))
            mem = kv_memory(model, method, bits, head_dim, args.fp16_first_layers)
            row = {"method": method, "avg_bits": bits, "fp16_first_layers": mem["fp16_first_layers"], "ppl": ppl, "scored_tokens": scored,
                   "seconds": round(time.time() - t, 1), **mem}
            if method == "hq":
                row["split"], row["search"] = args.hq_split, args.search
            if method == "tq":
                row["tq_scale"], row["tq_rotation"] = args.tq_scale, args.tq_rotation
            rows.append(row)
            print(f"[result] {method} bits={bits} ppl={ppl:.4f} bytes/head/token={mem['bytes_per_head_token']} ({row['seconds']}s)", flush=True)

    meta = {"model": args.model, "dataset": args.dataset, "seq_len": args.seq_len, "stride": args.stride,
            "tokens": int(ids.shape[1]), "dtype": args.dtype, "device": device, "head_dim": head_dim,
            "fp16_first_layers": args.fp16_first_layers, "fp16_layers": args.fp16_layers, "seed": args.seed,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
    full = next((r["ppl"] for r in rows if r["method"] == "full"), None)
    with open(args.out + ".md", "w") as f:
        f.write(f"# HayateQuant Level-1 PPL benchmark\n\n`{json.dumps(meta)}`\n\n")
        f.write("| method | avg bits | FP layers | PPL | vs FullKV | effective bits/coord | effective bytes/head/token | seconds |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            rel = f"{100 * (r['ppl'] / full - 1):+.2f}%" if full else "-"
            f.write(f"| {r['method']} | {r['avg_bits'] or 16} | {r['fp16_first_layers']} | {r['ppl']:.4f} | {rel} | {r['effective_bits_per_coord']:.3f} | {r['effective_bytes_per_head_token']:.2f} | {r['seconds']} |\n")
    print(f"[saved] {args.out}.json / {args.out}.md", flush=True)


if __name__ == "__main__":
    main()
