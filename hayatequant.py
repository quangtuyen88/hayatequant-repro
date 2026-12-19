"""
HayateQuant (HQ) Level-1 PyTorch prototype.

Reference: "HayateQuant: More Geometry per Bit with Folded Rotations for KV Cache
Quantization", ICLR 2027 submission, OpenReview forum XBZnOHUDxC
(paper.pdf in this folder; the PDF is the 26 Sep 2026 submission version).

Everything below follows the paper's equations where the paper specifies them.
Details the submission does not specify (candidate-table grid, Lloyd sample counts,
rotation seeds, numerical tolerance) are documented in README.md under "Gaps".

Conventions
-----------
* Vectors are rows: a batch of head vectors ``x`` has shape [N, d].
* Rotation is applied as ``y = x @ W.T`` (i.e. W x for column vectors), inverse ``y @ W``.
* Normalization (Section 2): s0 = ||x|| / sqrt(d); z = y / s0 has RMS 1. Codebooks
  are fit on RMS-normalized coordinates, so they are independent of vector scale.
* One signed fp16 scale per role vector is stored (Eq. 2, Appendix A.3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

EPS_DEFAULT = 1e-6  # Appendix A.3 "fixed numerical tolerance" (value not given in the paper)


# --------------------------------------------------------------------------- rotations
def sylvester_hadamard(d: int, dtype=torch.float64) -> torch.Tensor:
    """Unnormalized Sylvester-Hadamard matrix H_d with entries in {-1, +1}, H H^T = d I."""
    if d < 1 or (d & (d - 1)) != 0:
        raise ValueError(f"Sylvester Hadamard needs d a power of two, got {d}")
    H = torch.ones(1, 1, dtype=dtype)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def haar_orthogonal(n: int, gen: torch.Generator, dtype=torch.float64) -> torch.Tensor:
    """Haar-distributed orthogonal n x n matrix (QR of a Gaussian, sign-corrected)."""
    A = torch.randn(n, n, generator=gen, dtype=dtype)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
    return Q


def dense_haar_rotation(d: int, seed: int) -> torch.Tensor:
    return haar_orthogonal(d, torch.Generator().manual_seed(seed))


def folded_rotation(d: int, b: int, seed: int) -> torch.Tensor:
    """Eq. 6: W0 = bdiag(Q_1, ..., Q_{d/b}) H_d D_sigma / sqrt(d), materialized as one dense matrix."""
    if d % b != 0:
        raise ValueError(f"b={b} must divide d={d}")
    gen = torch.Generator().manual_seed(seed)
    signs = torch.where(torch.rand(d, generator=gen, dtype=torch.float64) < 0.5, -1.0, 1.0)  # D_sigma
    A = sylvester_hadamard(d) * signs.unsqueeze(0) / math.sqrt(d)  # H_d D_sigma / sqrt(d)
    blocks = [haar_orthogonal(b, gen) for _ in range(d // b)]
    B = torch.block_diag(*blocks)
    return B @ A


def randomized_hadamard(d: int, seed: int) -> torch.Tensor:
    """Randomized Hadamard transform H_d D_sigma / sqrt(d) (the TQ reference named in the rebuttal)."""
    if d < 1 or (d & (d - 1)) != 0:
        raise ValueError(f"Hadamard needs d a power of two, got {d}")
    gen = torch.Generator().manual_seed(seed)
    signs = torch.where(torch.rand(d, generator=gen, dtype=torch.float64) < 0.5, -1.0, 1.0)
    return sylvester_hadamard(d) * signs.unsqueeze(0) / math.sqrt(d)


def rotation_for_role(d: int, b: int, bits_per_coord: int, seed: int, rule: str = "paper") -> Tuple[torch.Tensor, str]:
    """Section 4.1: 'A role uses a dense Haar rotation at up to two code bits per coordinate
    and the folded hybrid transform above that rate.'"""
    if rule == "rand_hadamard":
        return randomized_hadamard(d, seed), "randomized_hadamard"
    if rule == "haar" or (rule == "paper" and bits_per_coord <= 2):
        return dense_haar_rotation(d, seed), "dense_haar"
    if rule in ("paper", "folded"):
        return folded_rotation(d, b, seed), "folded_hybrid"
    raise ValueError(rule)


# --------------------------------------------------------------------------- sources
def projected_sphere_blocks(n: int, d: int, b: int, gen: torch.Generator, dtype=torch.float64) -> torch.Tensor:
    """Samples of P_{d,b}: law of sqrt(d) * Pi U, U uniform on the sphere (Appendix B.5)."""
    g = torch.randn(n, d, generator=gen, dtype=dtype)
    u = g / g.norm(dim=1, keepdim=True)
    return math.sqrt(d) * u[:, :b]


def gaussian_blocks(n: int, b: int, gen: torch.Generator, dtype=torch.float64) -> torch.Tensor:
    return torch.randn(n, b, generator=gen, dtype=dtype)


# --------------------------------------------------------------------------- assignment helpers
def _nearest(z: torch.Tensor, C: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """Exact nearest codeword, ties -> smallest global index (Appendix A.3)."""
    out = torch.empty(z.shape[0], dtype=torch.long, device=z.device)
    for s in range(0, z.shape[0], chunk):
        dist = torch.cdist(z[s:s + chunk], C)  # [n, K]
        out[s:s + chunk] = dist.argmin(dim=1)  # argmin returns the first minimum -> smallest index
    return out


def lloyd_codebook(X: torch.Tensor, K: int, iters: int = 100, restarts: int = 4, seed: int = 0,
                   tol: float = 1e-10) -> torch.Tensor:
    """Lloyd / k-means on synthetic samples (Section 3.1 'multiple restarts')."""
    gen = torch.Generator().manual_seed(seed)
    best_C, best_cost = None, float("inf")
    n = X.shape[0]
    for _ in range(restarts):
        C = X[torch.randperm(n, generator=gen)[:K]].clone()
        prev = None
        for _ in range(iters):
            idx = _nearest(X, C)
            sums = torch.zeros_like(C).index_add_(0, idx, X)
            cnt = torch.bincount(idx, minlength=K)
            nonempty = cnt > 0
            C[nonempty] = sums[nonempty] / cnt[nonempty].unsqueeze(1).to(X.dtype)
            if (~nonempty).any():  # re-seed empty clusters with random samples
                C[~nonempty] = X[torch.randint(n, (int((~nonempty).sum()),), generator=gen)]
            cost = float(((X - C[idx]) ** 2).sum())
            if prev is not None and abs(prev - cost) <= tol * max(prev, 1e-30):
                break
            prev = cost
        idx = _nearest(X, C)
        cost = float(((X - C[idx]) ** 2).sum())
        if cost < best_cost:
            best_C, best_cost = C.clone(), cost
    return best_C


_CODEBOOK_CACHE: Dict[tuple, torch.Tensor] = {}
CODEBOOK_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "codebooks")


def get_codebook(b: int, bits_per_block: int, d: int = 128, source: str = "sphere",
                 n_samples: Optional[int] = None, seed: int = 1234, restarts: int = 4,
                 iters: int = 100) -> torch.Tensor:
    """Ordered codebook C in R^b with K = 2^{bits_per_block} entries, fit offline on synthetic data."""
    K = 1 << bits_per_block
    key = (b, bits_per_block, d, source, n_samples, seed, restarts, iters)
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]
    import os
    fname = os.path.join(CODEBOOK_DIR, "cb_b%d_bits%d_d%d_%s_n%s_s%d_r%d_i%d.pt" % (b, bits_per_block, d, source, n_samples, seed, restarts, iters))
    if os.path.exists(fname):
        C = torch.load(fname, weights_only=True)
        _CODEBOOK_CACHE[key] = C
        return C
    if n_samples is None:
        n_samples = max(20000, 300 * K)
    gen = torch.Generator().manual_seed(seed + 7919 * b + bits_per_block)
    X = projected_sphere_blocks(n_samples, d, b, gen) if source == "sphere" else gaussian_blocks(n_samples, b, gen)
    C = lloyd_codebook(X, K, iters=iters, restarts=restarts, seed=seed)
    # deterministic order: lexicographic by coordinates (any fixed order is valid; ties use index order)
    order = torch.arange(K)
    for j in reversed(range(b)):
        order = order[torch.argsort(C[order, j], stable=True)]
    C = C[order].contiguous()
    _CODEBOOK_CACHE[key] = C
    os.makedirs(CODEBOOK_DIR, exist_ok=True)
    torch.save(C, fname)
    return C


# --------------------------------------------------------------------------- candidate table
@dataclass
class CandidateTable:
    """Appendix B.4: partition [-L, L]^b into G^b equal-width cells; each cell stores the tau
    codewords nearest its center (distance, then global index). Rebuttal (UyEy): G=256, L=5, tau=2."""
    table: torch.Tensor  # [G^b, tau] long
    G: int
    L: float
    b: int
    tau: int

    @staticmethod
    def build(C: torch.Tensor, G: int = 256, L: float = 5.0, tau: int = 2) -> "CandidateTable":
        b = C.shape[1]
        tau = min(tau, C.shape[0])
        width = 2 * L / G
        axes = [-L + (torch.arange(G, dtype=C.dtype) + 0.5) * width] * b
        centers = torch.cartesian_prod(*axes) if b > 1 else axes[0].unsqueeze(1)
        idx = torch.empty(centers.shape[0], tau, dtype=torch.long)
        for s in range(0, centers.shape[0], 8192):
            dist = torch.cdist(centers[s:s + 8192], C)
            # stable sort keeps global index order on ties
            idx[s:s + 8192] = torch.argsort(dist, dim=1, stable=True)[:, :tau]
        return CandidateTable(idx, G, L, b, tau)

    def address(self, z: torch.Tensor) -> torch.Tensor:
        zc = z.clamp(-self.L, self.L)  # clipping only for the address
        width = 2 * self.L / self.G
        cell = torch.floor((zc + self.L) / width).long().clamp_(0, self.G - 1)
        addr = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        for j in range(self.b):
            addr = addr * self.G + cell[:, j]
        return addr

    def lookup(self, z: torch.Tensor) -> torch.Tensor:
        return self.table.to(z.device)[self.address(z)]  # [n, tau]


def candidate_assign(z: torch.Tensor, C: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Nearest candidate by distance to the ORIGINAL block; ties -> smallest global index."""
    dist = ((z.unsqueeze(1) - C[cand]) ** 2).sum(-1)
    order = torch.argsort(cand, dim=1, stable=True)  # candidates sorted by global index
    cand_s = torch.gather(cand, 1, order)
    dist_s = torch.gather(dist, 1, order)
    pos = dist_s.argmin(dim=1)  # first minimum among index-sorted candidates
    return torch.gather(cand_s, 1, pos.unsqueeze(1)).squeeze(1)


# --------------------------------------------------------------------------- codecs
@dataclass
class Encoded:
    idx: torch.Tensor     # [N, d/b] codeword indices
    scale: torch.Tensor   # [N] fp16-rounded scale stored as float32
    b: int


class RoleCodec:
    """One role (key or value) of one codec at a given per-coordinate code rate."""

    def __init__(self, d: int, bits: int, role: str, b: int = 2, rotation: str = "paper", seed: int = 0,
                 search: str = "candidate", scale_rule: Optional[str] = None, eps: float = EPS_DEFAULT,
                 codebook_source: str = "sphere", table_G: int = 256, table_L: float = 5.0, table_tau: int = 2,
                 device="cpu"):
        assert role in ("key", "value")
        assert d % b == 0
        self.d, self.bits, self.role, self.b = d, bits, role, b
        self.search, self.eps = search, eps
        self.scale_rule = scale_rule or ("nc" if role == "key" else "ls")  # Eq. 8 + text
        W, self.rotation_kind = rotation_for_role(d, b, bits, seed, rotation)
        self.W = W.to(device=device, dtype=torch.float32)
        self.C = get_codebook(b, b * bits, d=d, source=codebook_source).to(device=device, dtype=torch.float32)
        self.table = None
        if search == "candidate" and b > 1:
            self.table = CandidateTable.build(self.C.double().cpu(), table_G, table_L, table_tau)
            self.table.table = self.table.table.to(device)
        self.device = device

    def to(self, device):
        """Move rotation, codebook and candidate table to `device` (e.g. when KV states are on GPU)."""
        device = torch.device(device)
        if device != self.W.device:
            self.W = self.W.to(device)
            self.C = self.C.to(device)
            if self.table is not None:
                self.table.table = self.table.table.to(device)
            self.device = device
        return self

    def assign(self, z: torch.Tensor, search: Optional[str] = None) -> torch.Tensor:
        search = search or self.search
        N = z.shape[0]
        zb = z.reshape(-1, self.b)
        if search == "exhaustive" or self.table is None:
            idx = _nearest(zb, self.C)
        elif search == "candidate":
            idx = candidate_assign(zb, self.C, self.table.lookup(zb))
        else:
            raise ValueError(search)
        return idx.reshape(N, self.d // self.b)

    def codes(self, idx: torch.Tensor) -> torch.Tensor:
        return self.C[idx].reshape(idx.shape[0], self.d)

    def encode(self, x: torch.Tensor, search: Optional[str] = None) -> Encoded:
        x = x.to(torch.float32)
        N, d = x.shape
        norm = x.norm(dim=1)
        y = x @ self.W.T
        s0 = norm / math.sqrt(d)
        nonzero = norm > 0
        z = torch.where(nonzero.unsqueeze(1), y / s0.clamp_min(1e-30).unsqueeze(1), torch.zeros_like(y))
        idx = self.assign(z, search)
        chat = self.codes(idx)
        scale = torch.zeros(N, dtype=torch.float32, device=x.device)
        if self.scale_rule == "nc":
            cn = chat.norm(dim=1)
            ok = nonzero & (cn > self.eps)
            scale[ok] = norm[ok] / cn[ok]                       # snc = ||y|| / ||chat||
        elif self.scale_rule == "ls":
            cn2 = (chat ** 2).sum(1)
            ok = nonzero & (chat.norm(dim=1) > self.eps)
            sls = torch.zeros(N, device=x.device)
            sls[ok] = (y[ok] * chat[ok]).sum(1) / cn2[ok]
            # one LS reassignment followed by a refit (Section 3.3, Appendix A.3)
            redo = ok & (sls.abs() > self.eps)
            if redo.any():
                zr = y[redo] / sls[redo].unsqueeze(1)
                idx_r = self.assign(zr, search)
                idx[redo] = idx_r
                chat_r = self.codes(idx_r)
                cn_r = chat_r.norm(dim=1)
                yr = y[redo]
                new = torch.zeros_like(sls[redo])
                good = cn_r > self.eps
                new[good] = (yr[good] * chat_r[good]).sum(1) / (cn_r[good] ** 2)
                sls[redo] = new
            scale[ok] = sls[ok]
        elif self.scale_rule == "rms":
            # TQ as described in paper Section 2: store s = fp16(s0), s0 = ||y|| / sqrt(d); no refit
            scale[nonzero] = s0[nonzero]
        else:
            raise ValueError(self.scale_rule)
        idx[~nonzero] = 0  # zero input stores index one (1-based) == 0 (0-based), scale zero
        scale[~nonzero] = 0
        scale = scale.to(torch.float16).to(torch.float32)  # stored signed fp16
        return Encoded(idx, scale, self.b)

    def decode(self, e: Encoded) -> torch.Tensor:
        chat = self.codes(e.idx)
        yhat = e.scale.unsqueeze(1) * chat
        return yhat @ self.W

    def roundtrip(self, x: torch.Tensor, search: Optional[str] = None) -> torch.Tensor:
        return self.decode(self.encode(x, search))

    def bits_per_vector(self) -> int:
        return self.d * self.bits + 16


ALLOC = {2: (3, 1), 3: (4, 2), 4: (5, 3)}   # Table 5 fixed HQ splits (K bits, V bits) per coordinate
BALANCED = {2: (2, 2), 3: (3, 3), 4: (4, 4)}


class KVCodec:
    """Key/value pair codec.
    kind 'hq'        : HayateQuant, b=2 joint codebooks, NC keys / LS+reassign values, paper rotation rule.
    kind 'hq_scalar' : matched scalar control (b=1) with the same split and NC/LS scales (rebuttal control).
    kind 'tq'        : scalar TurboQuant-style reconstruction reference, balanced bits, dense Haar,
                       RMS scale s = fp16(s0) on both roles as stated in paper Section 2 (default
                       tq_scale="rms"). tq_scale="ls" reproduces the earlier LS + reassignment
                       reference; rotation="rand_hadamard" uses H_d D_sigma / sqrt(d).
    """

    def __init__(self, d: int, avg_bits: int, kind: str = "hq", split: str = "key_heavy",
                 search: str = "candidate", rotation: Optional[str] = None, seed: int = 0,
                 tq_scale: str = "rms", **kw):
        self.d, self.avg_bits, self.kind, self.split = d, avg_bits, kind, split
        kb, vb = (ALLOC if split == "key_heavy" else BALANCED)[avg_bits]
        self.kbits, self.vbits = kb, vb
        if kind == "hq":
            rot = rotation or "paper"
            self.key = RoleCodec(d, kb, "key", b=2, rotation=rot, seed=seed, search=search, **kw)
            self.value = RoleCodec(d, vb, "value", b=2, rotation=rot, seed=seed + 1, search=search, **kw)
        elif kind == "hq_scalar":
            # Matched scalar control (rebuttal: "identical rotations"): b = 1 codebooks, but each role
            # uses exactly the rotation HQ uses for that role at the same bit count (b = 2 folded
            # rotation above 2 bits, dense Haar at <= 2 bits). Before 2026-12-19 the b = 1 folded
            # rotation was used, which degenerates to a signed Hadamard transform.
            rot = rotation or "paper"
            self.key = RoleCodec(d, kb, "key", b=1, rotation=rot, seed=seed, **kw)
            self.value = RoleCodec(d, vb, "value", b=1, rotation=rot, seed=seed + 1, **kw)
            for rc, rb, sd in ((self.key, kb, seed), (self.value, vb, seed + 1)):
                W, kind_ = rotation_for_role(d, 2, rb, sd, rot)
                rc.W = W.to(device=rc.W.device, dtype=torch.float32)
                rc.rotation_kind = kind_
        elif kind == "tq":
            rot = rotation or "haar"
            self.kbits = self.vbits = avg_bits
            self.key = RoleCodec(d, avg_bits, "key", b=1, rotation=rot, seed=seed, scale_rule=tq_scale, **kw)
            self.value = RoleCodec(d, avg_bits, "value", b=1, rotation=rot, seed=seed + 1, scale_rule=tq_scale, **kw)
        else:
            raise ValueError(kind)

    def roundtrip_kv(self, k: torch.Tensor, v: torch.Tensor):
        shape_k, shape_v = k.shape, v.shape
        if self.key.W.device != k.device:
            self.key.to(k.device)
            self.value.to(k.device)
        kf = k.reshape(-1, shape_k[-1]).float()
        vf = v.reshape(-1, shape_v[-1]).float()
        return self.key.roundtrip(kf).reshape(shape_k), self.value.roundtrip(vf).reshape(shape_v)

    def logical_bytes_per_token_per_head(self) -> float:
        return (self.key.bits_per_vector() + self.value.bits_per_vector()) / 8


def stored_rate(avg_bits: float, d: int = 128) -> float:
    """Eq. 2: R_KV = beta_bar + 16/d bits per coordinate, averaged over keys and values."""
    return avg_bits + 16.0 / d


# --------------------------------------------------------------------------- HF cache wrappers
def make_caches():
    from transformers.cache_utils import Cache, DynamicLayer

    class _CodecLayer(DynamicLayer):
        codec: Optional[KVCodec] = None

        def update(self, key_states, value_states, *args, **kwargs):
            if self.codec is not None and key_states.shape[-1] == self.codec.d:
                kq, vq = self.codec.roundtrip_kv(key_states, value_states)
                key_states = kq.to(key_states.dtype)
                value_states = vq.to(value_states.dtype)
            return super().update(key_states, value_states, *args, **kwargs)

    class _CodecCacheBase:
        kind = "hq"

        def __init__(self, avg_bits: int = 3, head_dim: int = 128, split: str = "key_heavy",
                     search: str = "candidate", seed: int = 0, fp16_first_layers: int = 0,
                     fp16_layers=None, **kw):
            """fp16_first_layers: keep the KV cache of layers [0, fp16_first_layers) uncompressed
            (model precision, e.g. bf16/fp16). 0 = quantize every layer (paper's fixed HQ recipe)."""
            if fp16_first_layers < 0:
                raise ValueError("fp16_first_layers must be >= 0")
            self.codec = KVCodec(head_dim, avg_bits, kind=self.kind, split=split, search=search, seed=seed, **kw)
            codec = self.codec

            class Layer(_CodecLayer):
                pass

            Layer.codec = codec
            Cache.__init__(self, layer_class_to_replicate=Layer)
            self.avg_bits = avg_bits
            self.fp16_first_layers = int(fp16_first_layers)
            # fp16_layers: explicit set of layer indices kept uncompressed (diagnostic), e.g. {2}
            self.fp16_layers = set(int(i) for i in (fp16_layers or ()))

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            if self.layer_class_to_replicate is not None:
                while len(self.layers) <= layer_idx:
                    self.layers.append(self.layer_class_to_replicate())
            layer = self.layers[layer_idx]
            if layer_idx < self.fp16_first_layers or layer_idx in self.fp16_layers:
                saved, layer.codec = layer.codec, None
                try:
                    return Cache.update(self, key_states, value_states, layer_idx, *args, **kwargs)
                finally:
                    layer.codec = saved
            return Cache.update(self, key_states, value_states, layer_idx, *args, **kwargs)

    class HayateQuantCache(_CodecCacheBase, Cache):
        """Fake-quantized cache: every stored K/V vector is replaced by its HQ reconstruction."""
        kind = "hq"

    class HayateQuantScalarCache(_CodecCacheBase, Cache):
        kind = "hq_scalar"

    class TurboQuantCache(_CodecCacheBase, Cache):
        kind = "tq"

    class FullKVCache(Cache):
        kind = "full"

        def __init__(self, *a, **k):
            Cache.__init__(self, layer_class_to_replicate=DynamicLayer)

    return HayateQuantCache, HayateQuantScalarCache, TurboQuantCache, FullKVCache
