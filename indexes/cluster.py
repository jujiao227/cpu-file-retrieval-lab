"""IVF-Flat with spherical k-means and exact scoring inside selected lists."""
import numpy as np


class Index:
    def __init__(self, vectors, nlist=64):
        self.vectors = vectors
        if nlist < 1:
            raise ValueError("nlist must be positive")
        nlist = min(nlist, len(vectors))
        rng = np.random.default_rng(42)
        self.centers = vectors[rng.choice(len(vectors), nlist, replace=False)].copy()
        if not nlist:
            self.lists = []
            return

        for _ in range(15):
            labels = (vectors @ self.centers.T).argmax(axis=1)
            sums = np.zeros_like(self.centers)
            np.add.at(sums, labels, vectors)
            norms = np.linalg.norm(sums, axis=1, keepdims=True)
            # Retain the previous direction for empty clusters.
            np.divide(sums, norms, out=self.centers, where=norms > 0)

        labels = (vectors @ self.centers.T).argmax(axis=1)
        self.lists = [np.flatnonzero(labels == i).astype(np.int32) for i in range(nlist)]

    def search(self, query, k, nprobe=4):
        if k <= 0 or nprobe <= 0 or not self.lists:
            return []
        selected = np.argsort(-(self.centers @ query), kind="stable")[:nprobe]
        ids = np.concatenate([self.lists[i] for i in selected])
        scores = self.vectors[ids] @ query
        return ids[np.lexsort((ids, -scores))[:k]]
