from __future__ import annotations
from typing import List
import numpy as np


class SymbolClusterer:
	def __init__(self, n_clusters: int = 8, max_iter: int = 20, random_state: int | None = 42) -> None:
		self.n_clusters = n_clusters
		self.max_iter = max_iter
		self.random_state = random_state
		self.centroids: np.ndarray | None = None

	def fit(self, embeddings: np.ndarray) -> None:
		rng = np.random.default_rng(self.random_state)
		N = embeddings.shape[0]
		assert self.n_clusters <= N, "n_clusters must be <= number of samples"
		indices = rng.choice(N, size=self.n_clusters, replace=False)
		centroids = embeddings[indices].astype(np.float64)
		for _ in range(self.max_iter):
			dists = self._pairwise_sq_dists(embeddings, centroids)
			labels = np.argmin(dists, axis=1)
			new_centroids = np.vstack([
				embeddings[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
				for k in range(self.n_clusters)
			])
			if np.allclose(new_centroids, centroids):
				break
			centroids = new_centroids
		self.centroids = centroids

	def predict(self, embeddings: np.ndarray) -> List[int]:
		assert self.centroids is not None, "Call fit() before predict()"
		dists = self._pairwise_sq_dists(embeddings, self.centroids)
		return np.argmin(dists, axis=1).astype(int).tolist()

	@staticmethod
	def _pairwise_sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
		# (n,d) and (m,d) -> (n,m)
		X2 = np.sum(X * X, axis=1, keepdims=True)
		Y2 = np.sum(Y * Y, axis=1, keepdims=True).T
		XY = X @ Y.T
		return np.maximum(X2 + Y2 - 2.0 * XY, 0.0)
