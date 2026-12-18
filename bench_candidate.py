#!/usr/bin/env python3
"""Candidate-table search vs exhaustive search: index match rate and excess distortion
on 200,000 synthetic projected-sphere blocks (b=2, G=256, L=5, tau=2). Writes results/candidate_search.{json,md}."""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hayatequant as hq

rows = []
for bits in (1, 2, 3, 4, 5):
    role = hq.RoleCodec(128, bits, "key", b=2, rotation="folded", search="exhaustive")
    z = hq.projected_sphere_blocks(200000, 128, 2, torch.Generator().manual_seed(7)).float()
    ex = hq._nearest(z, role.C)
    tb = hq.CandidateTable.build(role.C.double().cpu(), 256, 5.0, 2)
    cd = hq.candidate_assign(z, role.C, tb.lookup(z))
    d_ex = ((z - role.C[ex]) ** 2).sum()
    d_cd = ((z - role.C[cd]) ** 2).sum()
    rows.append({"bits_per_block": 2 * bits, "codebook_size": int(role.C.shape[0]),
                 "match_rate": float((ex == cd).float().mean()),
                 "excess_distortion": float(d_cd / d_ex - 1)})
    print(rows[-1], flush=True)
os.makedirs("results", exist_ok=True)
json.dump({"blocks": 200000, "G": 256, "L": 5.0, "tau": 2, "rows": rows}, open("results/candidate_search.json", "w"), indent=2)
with open("results/candidate_search.md", "w") as f:
    f.write("# Candidate-table search vs exhaustive search (b=2, 256x256 grid, [-5,5]^2, tau=2)\n\n")
    f.write("| bits per 2-D code | codebook size | index match rate | excess distortion |\n|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['bits_per_block']} | {r['codebook_size']} | {100*r['match_rate']:.3f}% | {100*r['excess_distortion']:.4f}% |\n")
