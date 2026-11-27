"""Network portraits and the portrait divergence (Bagrow & Bollt, 2019).

The portrait of a graph is the matrix B[l, k] = number of nodes that have exactly k nodes at
shortest-path distance l (l = 0 is the node itself, so B[0, 1] = N). It encodes the distribution of
shortest paths and, through them, structure at all scales.

From a portrait, P(l, k) = k * B[l, k] / sum(k * B) is the probability that two randomly chosen nodes
are at distance l while the first one has k nodes in its l-shell. The portrait divergence (NPD) of
two graphs is the Jensen-Shannon divergence of their P, with base-2 logarithms, so it lies in [0, 1]:
0 for identical portraits, 1 for completely disjoint ones. Unreachable pairs (disconnected graphs)
are simply not counted in any shell.

Portraits are stored sparsely (only the non-zero entries of B): path-like graphs have a very large
diameter but only a few distinct (l, k) pairs, and a dense B would not fit in memory.
"""
from __future__ import annotations

from typing import NamedTuple

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path

_SHIFT = 1 << 32  # key = l * _SHIFT + k, independent of the graph size so portraits are comparable


class Portrait(NamedTuple):
    n_nodes: int
    keys: np.ndarray    # sorted keys of the non-zero entries of B
    counts: np.ndarray  # B at those entries
    prob: np.ndarray    # P(l, k)


def portrait(graph: nx.Graph, chunk: int = 256) -> Portrait:
    """Portrait of an undirected, unweighted graph (breadth-first search from every node)."""
    n = graph.number_of_nodes()
    if n == 0:
        raise ValueError("empty graph")
    adjacency = nx.to_scipy_sparse_array(graph, weight=None, format="csr")
    chunk_keys, chunk_counts = [], []
    for start in range(0, n, chunk):
        distances = shortest_path(adjacency, method="D", directed=False, unweighted=True,
                                  indices=np.arange(start, min(start + chunk, n)))
        keys = []
        for row in distances:
            shells = np.bincount(row[np.isfinite(row)].astype(np.int64))  # shells[l] = nodes at distance l
            keys.append(np.arange(len(shells), dtype=np.int64) * _SHIFT + shells)
        unique, count = np.unique(np.concatenate(keys), return_counts=True)
        chunk_keys.append(unique)
        chunk_counts.append(count)
    keys, inverse = np.unique(np.concatenate(chunk_keys), return_inverse=True)
    counts = np.bincount(inverse.ravel(), weights=np.concatenate(chunk_counts)).astype(np.int64)
    weight = (keys & (_SHIFT - 1)) * counts
    return Portrait(n, keys, counts, weight / weight.sum())


def portrait_matrix(p: Portrait) -> np.ndarray:
    """Dense B[l, k] (only sensible for small graphs; used for the example figures)."""
    l, k = p.keys >> 32, p.keys & (_SHIFT - 1)
    matrix = np.zeros((l.max() + 1, k.max() + 1), dtype=np.int64)
    matrix[l, k] = p.counts
    return matrix


def portrait_divergence(a: Portrait, b: Portrait) -> float:
    """Jensen-Shannon divergence (base 2) between the P(l, k) distributions of two portraits."""
    keys = np.union1d(a.keys, b.keys)
    p, q = np.zeros(len(keys)), np.zeros(len(keys))
    p[np.searchsorted(keys, a.keys)] = a.prob
    q[np.searchsorted(keys, b.keys)] = b.prob
    m = 0.5 * (p + q)

    def kl(x: np.ndarray) -> float:
        mask = x > 0
        return float(np.sum(x[mask] * np.log2(x[mask] / m[mask])))

    return float(np.clip(0.5 * kl(p) + 0.5 * kl(q), 0.0, 1.0))