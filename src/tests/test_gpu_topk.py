"""The GPU top-k must return exactly what the CPU kernel returns.

CuPy is not installed on CPU machines, so the test runs the GPU code path against a
NumPy/SciPy stand-in for the cupy API it uses. That checks the blocking, argpartition
and ordering logic; the real device run is checked in notebooks/kaggle_pipeline.ipynb.
"""
import sys
import types

import numpy as np
import scipy.sparse as sp

from src.stage2_search import topk_t


def _fake_cupy(monkeypatch):
    cp = types.ModuleType("cupy")
    for name in ("argpartition", "take_along_axis", "broadcast_to", "arange"):
        setattr(cp, name, getattr(np, name))
    cp.asnumpy = np.asarray
    cp.get_default_memory_pool = lambda: types.SimpleNamespace(free_all_blocks=lambda: None)
    cupyx = types.ModuleType("cupyx")
    cupyx_scipy = types.ModuleType("cupyx.scipy")
    csp = types.ModuleType("cupyx.scipy.sparse")
    csp.csr_matrix = sp.csr_matrix
    for mod, name in ((cp, "cupy"), (cupyx, "cupyx"), (cupyx_scipy, "cupyx.scipy"),
                      (csp, "cupyx.scipy.sparse")):
        monkeypatch.setitem(sys.modules, name, mod)


def _mats(seed=0):
    rng = np.random.default_rng(seed)
    q = sp.random(37, 60, density=0.15, random_state=rng, format="csr", dtype=np.float32)
    p = sp.random(250, 60, density=0.15, random_state=rng, format="csr", dtype=np.float32)
    norm = lambda m: sp.diags(1 / np.maximum(np.sqrt(m.multiply(m).sum(1)).A1, 1e-9)) @ m
    return norm(q).tocsr(), norm(p).tocsr()


def test_gpu_path_matches_cpu_kernel(monkeypatch):
    q, p = _mats()
    pool_t = p.T.tocsr()
    cpu = topk_t(q, pool_t, 5, 1)
    _fake_cupy(monkeypatch)
    monkeypatch.setenv("BER_GPU", "1")
    # A tiny block budget forces many sub-blocks, so the offset logic is exercised.
    monkeypatch.setenv("BER_GPU_BLOCK_BYTES", str(4 * 250 * 3))
    gpu = topk_t(q, pool_t, 5, 1)
    assert np.array_equal(cpu[0], gpu[0])
    assert np.array_equal(cpu[1], gpu[1])
    assert np.allclose(cpu[2], gpu[2], atol=1e-6)
