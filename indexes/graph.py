"""Directed k-NN graph with a ring for connectivity and batched best-first search."""
import numpy as np


class Index:
    def __init__(self, vectors, M=16):
        self.vectors = vectors
        n = len(vectors)
        if M < 1:
            raise ValueError("M must be positive")
        degree = min(M, max(n - 1, 0))
        self.edges = np.empty((n, degree), dtype=np.int32)
        order = np.random.default_rng(42).permutation(n)
        self.entries = order[:32].astype(np.int32)
        if not degree:
            return

        # Reserve one outgoing edge per node for a cycle through the corpus.
        self.edges[order, 0] = np.roll(order, -1)
        for start in range(0, n, 256):
            block = self.edges[start:start + 256]
            rows = np.arange(len(block))
            dist = -(vectors[start:start + len(block)] @ vectors.T)
            dist[rows, start + rows] = np.inf
            dist[rows, block[:, 0]] = np.inf
            block[:, 1:] = np.argpartition(dist, degree - 1, axis=1)[:, :degree - 1]

    def search(self, query, k, expansions=64):
        """Expand at most 'expansions' nodes, scoring each discovered ID once."""
        if k <= 0 or not len(self.entries):
            return []
        n = len(self.vectors)
        seen = np.zeros(n, dtype=bool)
        scores = np.full(n, -np.inf, dtype=self.vectors.dtype)
        frontier = self.entries
        seen[frontier] = True
        scores[frontier] = self.vectors[frontier] @ query
        while len(frontier) and expansions > 0:
            count = min(8, len(frontier), expansions)
            order = np.argpartition(-scores[frontier], count - 1)
            neighbors = self.edges[frontier[order[:count]]].ravel()
            fresh = np.unique(neighbors[~seen[neighbors]])
            seen[fresh] = True
            scores[fresh] = self.vectors[fresh] @ query
            frontier = np.concatenate((frontier[order[count:]], fresh))
            expansions -= count
        ids = np.flatnonzero(seen)
        return ids[np.argsort(-scores[ids], kind="stable")[:k]]
