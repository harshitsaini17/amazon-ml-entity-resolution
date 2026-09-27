"""GPU top-k cosine for Stage 2, a drop-in for `stage2_search.topk_t` (BER_GPU=1).

On the CPU, `sp_matmul_topn` is memory-bandwidth bound and a big country takes hours
per retriever. A GPU has ~10x the bandwidth: the query block times the pool (sparse x
sparse -> dense block) and the per-row top-k both run on device.

The dense similarity block is (rows x pool) float32, so queries are split into
sub-blocks that fit `BER_GPU_BLOCK_BYTES` (default 512 MB). Peak device memory is
~6x the block: the negated copy, argpartition's int64 indices and unravel_index
temporaries each rival it, so a 2 GB block ran a 15 GB T4 out of memory. The pool
matrix stays resident for the whole call.

Output contract matches topk_t: (query idx, pool idx, cosine), sorted by query asc,
cosine desc, pool idx asc, and only hits with cosine > 0 (sparse_dot_topn never returns
zero entries, so neither does this).
"""
from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sp


def topk_t_gpu(queries: sp.csr_matrix, pool_t: sp.csr_matrix,
               k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cupy as cp
    import cupyx.scipy.sparse as csp

    n_pool = pool_t.shape[1]
    budget = int(os.environ.get("BER_GPU_BLOCK_BYTES", str(512 * 1024 ** 2)))
    rows_per_block = max(1, budget // (4 * max(n_pool, 1)))
    pool_gpu = csp.csr_matrix(pool_t.astype(np.float32))
    out_q, out_p, out_c = [], [], []
    for start in range(0, queries.shape[0], rows_per_block):
        block = queries[start:start + rows_per_block].astype(np.float32)
        if block.nnz == 0:
            continue
        sim = (csp.csr_matrix(block) @ pool_gpu).toarray()      # (rows, n_pool) dense
        kk = min(k, n_pool)
        # argpartition then a sort of only k columns: O(pool) per row, not O(pool log pool).
        idx = cp.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        val = cp.take_along_axis(sim, idx, axis=1)
        keep = val > 0
        rows = cp.broadcast_to(cp.arange(sim.shape[0])[:, None], idx.shape)
        out_q.append(cp.asnumpy(rows[keep]) + start)
        out_p.append(cp.asnumpy(idx[keep]))
        out_c.append(cp.asnumpy(val[keep]))
        del sim, idx, val, keep, rows
    cp.get_default_memory_pool().free_all_blocks()
    if not out_q:
        e = np.empty(0, dtype=np.int64)
        return e, e, np.empty(0, dtype=np.float32)
    q = np.concatenate(out_q).astype(np.int64)
    p = np.concatenate(out_p).astype(np.int64)
    c = np.concatenate(out_c).astype(np.float32)
    order = np.lexsort((p, -c, q))
    return q[order], p[order], c[order]
