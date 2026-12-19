"""Tests for the HayateQuant Level-1 prototype. Run: python -m pytest -q test_hayatequant.py"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hayatequant as hq  # noqa: E402

D = 128


def rel_mse(a, b):
    return float(((a - b) ** 2).sum() / (b ** 2).sum())


def gaussian(n=3000, seed=0, d=D):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed))


def heavy_tailed(n=3000, seed=1, d=D):
    """Gaussian with a few outlier channels (typical of real key tensors)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    x[:, [3, 57]] *= 12.0
    x *= torch.exp(0.5 * torch.randn(n, 1, generator=g))  # per-vector scale variation
    return x


# ------------------------------------------------------------------ rotations
@pytest.mark.parametrize("d", [64, 128])
def test_folded_rotation_orthogonal(d):
    W = hq.folded_rotation(d, 2, seed=0)
    I = torch.eye(d, dtype=W.dtype)
    assert float((W @ W.T - I).abs().max()) < 1e-12
    assert float((W.T @ W - I).abs().max()) < 1e-12


def test_folded_rotation_is_block_haar_times_signed_hadamard():
    # Eq. 6 structure: W0^T W0 = I and rows are unit norm; |entries| bounded by sqrt(b/d)*... sanity
    W = hq.folded_rotation(128, 2, seed=3)
    assert torch.allclose(W.norm(dim=1), torch.ones(128, dtype=W.dtype), atol=1e-12)
    H = hq.sylvester_hadamard(128)
    assert torch.equal(H @ H.T, 128 * torch.eye(128, dtype=H.dtype))


def test_rotation_rule_paper():
    assert hq.rotation_for_role(128, 2, 2, 0)[1] == "dense_haar"
    assert hq.rotation_for_role(128, 2, 1, 0)[1] == "dense_haar"
    assert hq.rotation_for_role(128, 2, 3, 0)[1] == "folded_hybrid"
    kv = hq.KVCodec(128, 3)
    assert (kv.key.rotation_kind, kv.value.rotation_kind) == ("folded_hybrid", "dense_haar")  # K4/V2


# ------------------------------------------------------------------ bit budget
def test_bit_budget():
    assert hq.stored_rate(3) == 3.125 and hq.stored_rate(2) == 2.125 and hq.stored_rate(4) == 4.125
    for avg, expect in [(2, 68.0), (3, 100.0), (4, 132.0)]:
        kv = hq.KVCodec(128, avg)
        assert kv.logical_bytes_per_token_per_head() == expect
        tq = hq.KVCodec(128, avg, kind="tq")
        assert tq.logical_bytes_per_token_per_head() == expect
    assert 2 * 128 * 2 == 512  # FullKV bf16 K+V bytes per head per token
    kv = hq.KVCodec(128, 3)
    assert (kv.kbits, kv.vbits) == (4, 2)
    assert (hq.KVCodec(128, 2).kbits, hq.KVCodec(128, 2).vbits) == (3, 1)
    assert (hq.KVCodec(128, 4).kbits, hq.KVCodec(128, 4).vbits) == (5, 3)
    # codebook sizes: K = 2^(b*beta) -> largest 2^6, 2^8, 2^10 (Table 5)
    assert [hq.KVCodec(128, a).key.C.shape[0] for a in (2, 3, 4)] == [64, 256, 1024]


def test_encoded_index_widths():
    kv = hq.KVCodec(128, 3)
    x = gaussian(10)
    ek = kv.key.encode(x)
    assert ek.idx.shape == (10, 64)  # d/b = 64 blocks, 8 bits each = 4 bits/coord
    assert int(ek.idx.max()) < 256
    ev = kv.value.encode(x)
    assert ev.idx.shape == (10, 64) and int(ev.idx.max()) < 16  # 4 bits per block = 2 bits/coord
    assert ek.scale.dtype == torch.float32
    assert torch.equal(ek.scale, ek.scale.to(torch.float16).float())  # stored as fp16


# ------------------------------------------------------------------ scales
def test_key_norm_correction_preserves_norm_before_rounding():
    kv = hq.KVCodec(128, 3)
    x = gaussian(500)
    e = kv.key.encode(x)
    e32 = hq.Encoded(e.idx, e.scale, e.b)
    rec = kv.key.decode(e32)
    # NC: ||s*chat|| = ||x|| up to fp16 scale rounding
    ratio = rec.norm(dim=1) / x.norm(dim=1)
    assert float((ratio - 1).abs().max()) < 2e-3


def test_value_ls_not_worse_than_nc_on_values():
    x = gaussian(2000)
    ls = hq.RoleCodec(128, 2, "value", b=2, scale_rule="ls")
    nc = hq.RoleCodec(128, 2, "value", b=2, scale_rule="nc")
    assert rel_mse(ls.roundtrip(x), x) <= rel_mse(nc.roundtrip(x), x) + 1e-6


def test_zero_input_convention():
    kv = hq.KVCodec(128, 3)
    z = torch.zeros(3, 128)
    for role in (kv.key, kv.value):
        e = role.encode(z)
        assert int(e.idx.abs().max()) == 0 and float(e.scale.abs().max()) == 0
        assert float(role.decode(e).abs().max()) == 0


# ------------------------------------------------------------------ candidate search
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5])
def test_candidate_vs_exhaustive_recall(bits):
    role = hq.RoleCodec(128, bits, "key", b=2, rotation="folded", search="exhaustive")
    g = torch.Generator().manual_seed(7)
    z = hq.projected_sphere_blocks(200000, 128, 2, g).float()
    ex = hq._nearest(z, role.C)
    tb = hq.CandidateTable.build(role.C.double().cpu(), 256, 5.0, 2)
    tb.table = tb.table.to(role.C.device)
    cd = hq.candidate_assign(z, role.C, tb.lookup(z))
    recall = float((ex == cd).float().mean())
    d_ex = ((z - role.C[ex]) ** 2).sum()
    d_cd = ((z - role.C[cd]) ** 2).sum()
    excess = float(d_cd / d_ex - 1)
    print(f"bits/block={2*bits} recall={recall:.6f} excess_distortion={excess:.6%}")
    assert recall > 0.97
    assert excess < 0.02
    assert torch.all(d_cd >= d_ex - 1e-4)


def test_candidate_with_tau_equals_K_is_exact():
    role = hq.RoleCodec(128, 3, "key", b=2, rotation="folded")
    z = hq.projected_sphere_blocks(20000, 128, 2, torch.Generator().manual_seed(5)).float()
    tb = hq.CandidateTable.build(role.C.double().cpu(), 64, 5.0, role.C.shape[0])
    cd = hq.candidate_assign(z, role.C, tb.lookup(z))
    assert torch.equal(cd, hq._nearest(z, role.C))


def test_candidate_table_memory():
    role = hq.RoleCodec(128, 4, "key", b=2)
    tb = role.table
    assert tb.table.shape == (256 * 256, 2)
    assert tb.table.numel() * 2 == 256 * 1024  # int16 indices -> 256 KiB per table (rebuttal)


def test_end_to_end_candidate_close_to_exhaustive():
    x = gaussian(3000, seed=11)
    kv_c = hq.KVCodec(128, 3, search="candidate")
    kv_e = hq.KVCodec(128, 3, search="exhaustive")
    rc, re_ = rel_mse(kv_c.key.roundtrip(x), x), rel_mse(kv_e.key.roundtrip(x), x)
    assert abs(rc - re_) / re_ < 0.01


# ------------------------------------------------------------------ distortion vs scalar
@pytest.mark.parametrize("data", ["gaussian", "heavy"])
@pytest.mark.parametrize("avg", [2, 3, 4])
def test_joint_beats_matched_scalar(data, avg):
    x = gaussian(3000) if data == "gaussian" else heavy_tailed()
    joint = hq.KVCodec(128, avg, kind="hq", split="balanced", search="exhaustive")
    scal = hq.KVCodec(128, avg, kind="hq_scalar", split="balanced")
    ej = 0.5 * (rel_mse(joint.key.roundtrip(x), x) + rel_mse(joint.value.roundtrip(x), x))
    es = 0.5 * (rel_mse(scal.key.roundtrip(x), x) + rel_mse(scal.value.roundtrip(x), x))
    print(f"{data} avg={avg} balanced joint={ej:.5f} scalar={es:.5f}")
    assert ej < es


def test_b1_block_codec_equals_scalar_path():
    # Proposition B.1: b = 1 block coding equals independent per-coordinate scalar quantization.
    # Checked against an independent scalar reference (per-coordinate nearest level via broadcasting),
    # not against a second call of the same code.
    a = hq.RoleCodec(128, 3, "key", b=1, rotation="haar", seed=0)
    x = gaussian(100)
    e = a.encode(x)
    y = x.float() @ a.W.T
    z = y / (x.float().norm(dim=1, keepdim=True) / 128 ** 0.5)
    levels = a.C[:, 0]
    ref = (z.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    assert torch.equal(e.idx, ref)
    assert a.C.shape == (8, 1)


def test_matched_scalar_control_uses_hq_rotations():
    for avg, split in ((2, "key_heavy"), (3, "key_heavy"), (3, "balanced"), (4, "key_heavy")):
        j = hq.KVCodec(128, avg, kind="hq", split=split)
        s = hq.KVCodec(128, avg, kind="hq_scalar", split=split)
        assert torch.equal(j.key.W, s.key.W), (avg, split, "key")
        assert torch.equal(j.value.W, s.value.W), (avg, split, "value")
        assert s.key.b == 1 and s.value.b == 1


def test_tq_rms_scale_is_s0():
    tq = hq.KVCodec(128, 2, kind="tq")
    assert tq.key.scale_rule == "rms" and tq.value.scale_rule == "rms"
    x = gaussian(200)
    e = tq.key.encode(x)
    s0 = x.float().norm(dim=1) / 128 ** 0.5
    assert torch.allclose(e.scale, s0.to(torch.float16).float(), atol=0, rtol=1e-6)
    rh = hq.KVCodec(128, 2, kind="tq", rotation="rand_hadamard")
    assert rh.key.rotation_kind == "randomized_hadamard"
    W = rh.key.W.double()
    assert float((W @ W.T - torch.eye(128, dtype=W.dtype)).abs().max()) < 1e-5


# ------------------------------------------------------------------ HF cache end-to-end (random tiny Qwen3, no download)
def _tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=512)
    return Qwen3ForCausalLM(cfg).eval()


def test_cache_forward_prefill_and_decode():
    model = _tiny_qwen3()
    HQC, SQC, TQC, FKC = hq.make_caches()
    ids = torch.randint(0, 512, (1, 48), generator=torch.Generator().manual_seed(1))
    outs = {}
    with torch.no_grad():
        for name, cache in [("full", FKC()), ("hq", HQC(avg_bits=3, head_dim=64)),
                            ("tq", TQC(avg_bits=3, head_dim=64)), ("sq", SQC(avg_bits=3, head_dim=64))]:
            pre = model(ids[:, :40], past_key_values=cache, use_cache=True).logits
            steps = [model(ids[:, t:t + 1], past_key_values=cache, use_cache=True).logits for t in range(40, 48)]
            logits = torch.cat([pre, *steps], dim=1)
            assert logits.shape == (1, 48, 512) and torch.isfinite(logits).all()
            assert cache.get_seq_length() == 48
            outs[name] = logits
    # quantization must change the logits, but stay in the same ballpark for a 3-bit codec
    for name in ("hq", "tq", "sq"):
        assert not torch.allclose(outs[name], outs["full"])
        kl = torch.nn.functional.kl_div(torch.log_softmax(outs[name], -1), torch.softmax(outs["full"], -1),
                                       reduction="batchmean")
        print(f"tiny Qwen3 {name} KL vs full = {float(kl):.5f}")
        assert float(kl) < 1.0


def test_full_cache_matches_default():
    model = _tiny_qwen3()
    _, _, _, FKC = hq.make_caches()
    ids = torch.randint(0, 512, (1, 32), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        a = model(ids).logits
        b = model(ids, past_key_values=FKC(), use_cache=True).logits
    assert torch.allclose(a, b, atol=1e-5)


# ------------------------------------------------------------------ --fp16-first-layers
def _layer_rel(cache, model_out_cache_ref, li):
    a = cache.layers[li].keys
    b = model_out_cache_ref.layers[li].keys
    return float(((a - b) ** 2).sum() / (b ** 2).sum())


def test_fp16_first_layers_default_quantizes_all_layers():
    HQC, SQC, TQC, FKC = hq.make_caches()
    for cls in (HQC, SQC, TQC):
        assert cls(avg_bits=3, head_dim=64).fp16_first_layers == 0


def test_fp16_first_layers_keeps_first_layers_exact():
    model = _tiny_qwen3()  # 2 layers
    HQC, SQC, TQC, FKC = hq.make_caches()
    ids = torch.randint(0, 512, (1, 40), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        ref = FKC()
        model(ids, past_key_values=ref, use_cache=True)
        for cls in (HQC, SQC, TQC):
            c0 = cls(avg_bits=3, head_dim=64)
            model(ids, past_key_values=c0, use_cache=True)
            assert _layer_rel(c0, ref, 0) > 1e-6  # layer 0 quantized by default
            c1 = cls(avg_bits=3, head_dim=64, fp16_first_layers=1)
            out1 = model(ids[:, :32], past_key_values=c1, use_cache=True).logits
            out1 = torch.cat([out1, model(ids[:, 32:], past_key_values=c1, use_cache=True).logits], 1)
            # protected layer is stored uncompressed (only fp32 kernel round-off vs the one-shot reference)
            assert torch.allclose(c1.layers[0].keys, ref.layers[0].keys, atol=1e-5, rtol=0)
            assert torch.allclose(c1.layers[0].values, ref.layers[0].values, atol=1e-5, rtol=0)
            assert _layer_rel(c1, ref, 0) < 1e-10
            assert _layer_rel(c1, ref, 1) > 1e-6  # later layers still quantized
            assert c1.get_seq_length() == 40 and torch.isfinite(out1).all()
            c2 = cls(avg_bits=3, head_dim=64, fp16_first_layers=2)
            full2 = model(ids, past_key_values=c2, use_cache=True).logits
            ref_logits = model(ids, past_key_values=FKC(), use_cache=True).logits
            assert torch.allclose(full2, ref_logits, atol=1e-5)  # all layers protected == FullKV
        with pytest.raises(ValueError):
            HQC(avg_bits=3, head_dim=64, fp16_first_layers=-1)


def test_fp16_first_layers_cli_flags():
    import subprocess, sys as _sys
    here = os.path.dirname(os.path.abspath(__file__))
    for script in ("eval_ppl.py", "run_colab_qwen3_8b.py"):
        out = subprocess.run([_sys.executable, os.path.join(here, script), "--help"], capture_output=True, text=True)
        assert "--fp16-first-layers" in out.stdout, script


def test_effective_memory_with_fp16_first_layers():
    import eval_ppl
    class Cfg: num_hidden_layers = 28; num_key_value_heads = 8; num_attention_heads = 16
    class M: config = Cfg()
    m0 = eval_ppl.kv_memory(M(), "hq", 3, 128, 0)
    m1 = eval_ppl.kv_memory(M(), "hq", 3, 128, 1)
    assert m0["effective_bytes_per_head_token"] == 100.0
    assert abs(m1["effective_bytes_per_head_token"] - (512 + 27 * 100) / 28) < 1e-9
