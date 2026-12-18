#!/usr/bin/env python3
"""Colab (A100 / G4) runner for the full Qwen3-8B WikiText-2 benchmark.

Checks all required imports first (installs only missing ones), then runs eval_ppl.py for
FullKV, scalar TurboQuant reference, matched scalar HQ control and HayateQuant at 2/3/4 bits,
and writes JSON + Markdown reports under results/ so nothing is lost before the VM is shut down.

Usage (Colab cell):  !python run_colab_qwen3_8b.py            # full WikiText-2 test
                     !python run_colab_qwen3_8b.py --max-tokens 32768   # quicker run
"""
import argparse
import importlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIRED = {"torch": "torch", "transformers": "transformers", "datasets": "datasets", "accelerate": "accelerate"}


def ensure_imports():
    missing = []
    for mod, pip in REQUIRED.items():
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pip)
    if missing:
        print(f"[setup] installing missing: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
        importlib.invalidate_caches()
        still = [m for m in REQUIRED if not _ok(m)]
        if still:
            sys.exit(f"[setup] still missing after install: {still}")
    import torch
    print(f"[check] imports OK; torch {torch.__version__}; cuda={torch.cuda.is_available()} "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", flush=True)


def _ok(m):
    try:
        importlib.import_module(m)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--bits", default="2,3,4")
    ap.add_argument("--dataset", default="wikitext2")
    ap.add_argument("--fp16-first-layers", type=int, default=0,
                    help="keep the first N layers' KV cache uncompressed (0 = quantize all layers)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    ensure_imports()  # before any weight download
    os.makedirs(a.out_dir, exist_ok=True)
    tag = a.model.split("/")[-1]
    suffix = f"_fp{a.fp16_first_layers}" if a.fp16_first_layers else ""
    out = os.path.join(a.out_dir, f"ppl_{tag}_{a.dataset}{suffix}")
    cmd = [sys.executable, os.path.join(HERE, "eval_ppl.py"), "--model", a.model, "--dataset", a.dataset,
           "--bits", a.bits, "--methods", "full,tq,hq_scalar,hq", "--max-tokens", str(a.max_tokens), "--fp16-first-layers", str(a.fp16_first_layers), "--out", out]
    print("[run]", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    # balanced K3/V3 HQ at 3 bits (paper Table 4 comparison), cheap extra run
    cmd2 = [sys.executable, os.path.join(HERE, "eval_ppl.py"), "--model", a.model, "--dataset", a.dataset,
            "--bits", "3", "--methods", "hq", "--hq-split", "balanced", "--max-tokens", str(a.max_tokens),
            "--fp16-first-layers", str(a.fp16_first_layers),
            "--out", out + "_hq_balanced3"]
    rc2 = subprocess.call(cmd2)
    print(f"[done] reports in {a.out_dir}; exit codes {rc}, {rc2}. Download results/ before shutting the VM down.", flush=True)
    sys.exit(rc or rc2)


if __name__ == "__main__":
    main()
