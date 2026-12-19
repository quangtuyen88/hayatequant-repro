#!/usr/bin/env python3
"""Reconstruction-distortion benchmark: synthetic Gaussian / heavy-tailed vectors and REAL KV tensors
captured from a HF causal LM (default Qwen/Qwen3-0.6B). Writes results/distortion.{json,md}."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hayatequant as hq


def rel_mse(a, b):
    return float(((a.float() - b.float()) ** 2).sum() / (b.float() ** 2).sum())


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).mean())


def capture_real_kv(model_path, n_tokens=2048):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).eval()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, :n_tokens]
    with torch.no_grad():
        out = model(ids, use_cache=True)
    cache = out.past_key_values
    layers = cache.layers if hasattr(cache, "layers") else None
    ks, vs = [], []
    L = len(layers)
    for li in sorted({0, 1, L // 2, L - 1}):
        k = layers[li].keys  # [B, Hkv, S, d]
        v = layers[li].values
        ks.append((li, k[0].permute(1, 0, 2).reshape(-1, k.shape[-1]).clone()))
        vs.append((li, v[0].permute(1, 0, 2).reshape(-1, v.shape[-1]).clone()))
    return ks, vs, int(ids.shape[1])


def evaluate(name, K, V, rows):
    d = K.shape[1]
    for avg in (2, 3, 4):
        configs = [("hq", "key_heavy", "candidate"), ("hq", "key_heavy", "exhaustive"), ("hq", "balanced", "exhaustive"),
                   ("hq_scalar", "key_heavy", "exhaustive"), ("hq_scalar", "balanced", "exhaustive"), ("tq", "balanced", "exhaustive")]
        for kind, split, search in configs:
            c = hq.KVCodec(d, avg, kind=kind, split=split, search=search)
            Kq, Vq = c.roundtrip_kv(K, V)
            rows.append({"data": name, "avg_bits": avg, "codec": kind, "split": split, "search": search,
                         "kbits": c.kbits, "vbits": c.vbits,
                         "key_rel_mse": rel_mse(Kq, K), "value_rel_mse": rel_mse(Vq, V),
                         "key_cos": cos(Kq, K), "value_cos": cos(Vq, V),
                         "bytes_per_head_token": c.logical_bytes_per_token_per_head()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--out", default="results/distortion")
    a = ap.parse_args()
    torch.manual_seed(0)
    rows = []
    g = torch.Generator().manual_seed(0)
    G = torch.randn(8192, 128, generator=g)
    evaluate("gaussian", G, torch.randn(8192, 128, generator=g), rows)
    Hk = torch.randn(8192, 128, generator=g); Hk[:, [3, 57]] *= 12
    Hv = torch.randn(8192, 128, generator=g); Hv[:, [10]] *= 8
    evaluate("heavy_tailed_outliers", Hk, Hv, rows)
    meta = {}
    if a.model:  # local directory or Hugging Face Hub id (Hub ids used to be skipped silently)
        ks, vs, n = capture_real_kv(a.model, a.tokens)
        meta = {"real_model": a.model, "real_tokens": n, "layers_captured": [li for li, _ in ks]}
        K = torch.cat([k for _, k in ks]); V = torch.cat([v for _, v in vs])
        meta["real_vectors_per_role"] = int(K.shape[0])
        evaluate("real_kv_" + os.path.basename(a.model), K, V, rows)
        for li, k in ks:
            v = dict(vs)[li]
            evaluate(f"real_kv_layer{li}", k, v, rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"meta": meta, "rows": rows}, open(a.out + ".json", "w"), indent=2)
    with open(a.out + ".md", "w") as f:
        f.write("# Reconstruction distortion (relative MSE = ||x_hat-x||^2 / ||x||^2)\n\n")
        f.write("| data | avg bits | codec | split | search | K/V bits | key relMSE | value relMSE | key cos | value cos |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['data']} | {r['avg_bits']} | {r['codec']} | {r['split']} | {r['search']} | {r['kbits']}/{r['vbits']} | "
                    f"{r['key_rel_mse']:.5f} | {r['value_rel_mse']:.5f} | {r['key_cos']:.5f} | {r['value_cos']:.5f} |\n")
    print(open(a.out + ".md").read())


if __name__ == "__main__":
    main()
