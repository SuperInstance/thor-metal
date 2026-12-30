#!/usr/bin/env python3
"""Validation tests for the sequential NVFP4 transport core.

  1. vectorised == exact Fraction reference on random/adversarial blocks
  2. exact down + affine guard + clamp == nvfp4_transport.transport() bit-for-bit
  3. pointwise order: down <= raw <= up (nearest in between) for every arm
  4. product of down-quantised e-values <= product of raw e-values
  5. null processes have E[e] ~ 1
  6. seqe_guard.SeqEGuard first-rejection step == e-process wealth threshold
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seq_transport as st  # noqa: E402

WHEEL = "/home/caseydigennaro/fleet-handoff/pypi-pending/seqe-guard/dist/seqe_guard-0.1.0-py3-none-any.whl"
sys.path.insert(0, WHEEL)
import seqe_guard  # noqa: E402


def test_vec_matches_exact_nvfp4():
    rng = np.random.default_rng(12345)
    blocks = []
    # random bounded e-values, continuous and dyadic
    blocks.append(1.0 + 0.5 * (2 * rng.random(800) - 1))
    blocks.append(1.0 + 0.5 * rng.choice([-1.0, 1.0], 800))
    blocks.append(np.exp(rng.normal(0, 1, 800)))
    # adversarial: exact grid-aligned and near-boundary values
    adv = [0.5, 0.75, 1.0, 1.25, 1.5, 0.625, 1.375, 0.5625, 1.0625]
    blocks.append(rng.choice(adv, 400))
    # one huge value next to small ones (heavy-tail block scale)
    ht = np.exp(rng.normal(0, 2, 800))
    blocks.append(ht)
    for bi, vals in enumerate(blocks):
        for pol in st.POLICIES:
            ex = st.quantize_nvfp4_exact(vals, pol)
            ve = st.quantize_nvfp4_vec(vals, pol)
            diff = np.abs(ex - ve)
            bad = diff > 0
            assert not bad.any(), (bi, pol, int(bad.sum()), float(diff.max()),
                                   [(float(vals[i]), float(ex[i]), float(ve[i]))
                                    for i in np.flatnonzero(bad)[:5]])
    print("PASS test_vec_matches_exact_nvfp4 (%d streams x 3 policies, 0 diffs)" % len(blocks))


def test_vec_matches_exact_e4m3():
    rng = np.random.default_rng(54321)
    vals = np.concatenate([
        1.0 + 0.5 * (2 * rng.random(600) - 1),
        np.exp(rng.normal(0, 2, 400)),
        np.array([0.5, 0.75, 1.0, 1.25, 1.5]),
    ])
    for pol in st.POLICIES:
        ex = st.quantize_e4m3_exact(vals, pol)
        ve = st.quantize_e4m3_vec(vals, pol)
        bad = ex != ve
        assert not bad.any(), (pol, int(bad.sum()))
    print("PASS test_vec_matches_exact_e4m3 (3 policies, 0 diffs)")


def test_transport_codec_parity():
    """Exact down + affine guard + clamp == nvfp4_transport.transport."""
    rng = np.random.default_rng(999)
    for eps in (0.05, 0.25, 0.5):
        for trial in range(20):
            vals = list(1.0 + 0.5 * (2 * rng.random(st.BLOCK_SIZE) - 1))
            vals = [float(v) for v in vals]
            res = st.nt.transport(vals, eps=eps, c=eps)
            ours = st.quantize_nvfp4_exact(vals, "down", guard_eps=eps, clamp=eps)
            assert np.array_equal(ours, np.array(res.transported)), (eps, trial)
            # integer codes as well
            # (decoded values match -> wire payload matches)
    print("PASS test_transport_codec_parity (20 blocks x 3 eps, bit-identical)")


def test_pointwise_order():
    rng = np.random.default_rng(777)
    vals = np.concatenate([
        1.0 + 0.5 * (2 * rng.random(2000) - 1),
        np.exp(rng.normal(0, 1.5, 1000)),
    ])
    for mode, qf in (("nvfp4", st.quantize_nvfp4_vec), ("e4m3", st.quantize_e4m3_vec)):
        d = qf(vals, "down")
        n = qf(vals, "nearest")
        u = qf(vals, "up")
        assert np.all(d <= vals + 0.0), mode
        assert np.all(u >= vals - 0.0), mode
        assert np.all(d <= n + 0.0) and np.all(n <= u + 0.0), mode
    # block-product inequality for down
    v = 1.0 + 0.5 * (2 * rng.random(1600) - 1)
    d = st.quantize_nvfp4_vec(v, "down")
    p_raw = np.prod(v.reshape(-1, 16), axis=1)
    p_q = np.prod(d.reshape(-1, 16), axis=1)
    assert np.all(p_q <= p_raw + 1e-12)
    print("PASS test_pointwise_order (down <= raw <= up; block product down <= raw)")


def test_null_means():
    rng = np.random.default_rng(2026)
    n = 400_000
    for proc, param, tol in (("bernoulli", 0.5, 0.01),
                             ("bounded_uniform", 0.0, 0.01),
                             ("pcal", 0.0, 0.02)):
        e = st.generate_evalues(proc, param, n, rng)
        m = float(e.mean())
        assert abs(m - 1.0) < tol, (proc, m)
        print("  null mean %-16s %.5f" % (proc, m))
    # alternative means > 1
    for proc, param in (("bernoulli", 0.6), ("bounded_uniform", 0.25), ("pcal", 0.5)):
        e = st.generate_evalues(proc, param, n, rng)
        assert float(e.mean()) > 1.0, (proc, param)
    print("PASS test_null_means")


def test_seqe_guard_parity():
    """Our wealth-threshold rejection step == SeqEGuard.observe_e first discovery."""
    alpha = 0.05
    log_thr = np.log(1.0 / alpha)
    rng = np.random.default_rng(4242)
    checked = 0
    for proc, param in (("bernoulli", 0.75), ("bounded_uniform", 0.5),
                        ("bounded_uniform", 0.0), ("pcal", 0.5)):
        for seed in range(4):
            r = np.random.default_rng([4242, seed, hash((proc, param)) & 0xffff])
            e = st.generate_evalues(proc, param, 4000, r)
            for arm, qf in (("fp64", lambda x: x),
                            ("nvfp4-down", st.QUANTIZERS["nvfp4-down"]),
                            ("nvfp4-nearest", st.QUANTIZERS["nvfp4-nearest"]),
                            ("nvfp4-up", st.QUANTIZERS["nvfp4-up"]),
                            ("e4m3-down", st.QUANTIZERS["e4m3-down"])):
                d = qf(e)
                with np.errstate(divide="ignore"):
                    logd = np.log(d)
                csum = np.cumsum(logd)
                ours = None
                if np.any(csum >= log_thr):
                    ours = int(np.argmax(csum >= log_thr)) + 1
                g = seqe_guard.SeqEGuard(alpha)
                theirs = None
                for t, x in enumerate(d, start=1):
                    b = g.observe_e(float(x), include=True)
                    if b >= 1:
                        theirs = t
                        break
                assert ours == theirs, (proc, param, seed, arm, ours, theirs)
                checked += 1
    print("PASS test_seqe_guard_parity (%d streams; rejection step identical)" % checked)


if __name__ == "__main__":
    test_vec_matches_exact_nvfp4()
    test_vec_matches_exact_e4m3()
    test_transport_codec_parity()
    test_pointwise_order()
    test_null_means()
    test_seqe_guard_parity()
    print("ALL TESTS PASSED")
