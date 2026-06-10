"""ALS recommender via implicit."""
import contextlib
import os

import numpy as np
from scipy.sparse import csr_matrix

try:
    import implicit
    IMPLICIT_AVAILABLE = True
except ImportError:
    IMPLICIT_AVAILABLE = False


@contextlib.contextmanager
def _blas_one_thread():
    try:
        import threadpoolctl

        with threadpoolctl.threadpool_limits(limits=1, user_api="blas"):
            yield
        return
    except ImportError:
        pass
    keys = (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    saved = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _recommend_implicit(model, ratings_matrix, user_id, n_items, items_to_ignore):
    if items_to_ignore is None:
        items_to_ignore = set()
    if ratings_matrix is None:
        raise ValueError("Model must be fitted before recommendation")
    user_items = ratings_matrix[user_id]
    n_cat = ratings_matrix.shape[1]
    request_n = min(n_cat, max(n_items, min(n_items * 2, n_items + 2048)))
    recs, scores = model.recommend(
        user_id, user_items, N=request_n, filter_already_liked_items=True
    )
    out = [(int(i), float(s)) for i, s in zip(recs, scores) if i not in items_to_ignore]
    return out[:n_items]


class ALS:
    def __init__(
        self,
        n_factors=50,
        n_iterations=20,
        regularization=0.01,
        random_state=42,
        *,
        train_popularity_blend: float = 0.0,
    ):
        if not IMPLICIT_AVAILABLE:
            raise ImportError("implicit required. Install with: pip install implicit")
        self.train_popularity_blend = float(train_popularity_blend)
        self._pop_norm: np.ndarray | None = None
        with _blas_one_thread():
            self.model = implicit.als.AlternatingLeastSquares(
                factors=n_factors,
                iterations=n_iterations,
                regularization=regularization,
                random_state=random_state,
                use_gpu=False,
            )
        self.ratings_matrix = None

    def fit(self, ratings_matrix):
        if not isinstance(ratings_matrix, csr_matrix):
            ratings_matrix = csr_matrix(ratings_matrix)
        self.ratings_matrix = ratings_matrix
        col_counts = np.asarray(ratings_matrix.sum(axis=0)).ravel()
        lp = np.log1p(col_counts.astype(np.float64))
        pmin, pmax = float(lp.min()), float(lp.max())
        self._pop_norm = (lp - pmin) / (pmax - pmin + 1e-12)
        with _blas_one_thread():
            self.model.fit(ratings_matrix)

    def recommend(self, user_id, n_items=10, items_to_ignore=None):
        if self.train_popularity_blend <= 0 or self._pop_norm is None:
            return _recommend_implicit(
                self.model, self.ratings_matrix, user_id, n_items, items_to_ignore
            )
        if items_to_ignore is None:
            items_to_ignore = set()
        user_items = self.ratings_matrix[user_id]
        n_cat = self.ratings_matrix.shape[1]
        request_n = min(n_cat, max(n_items + 2048, min(n_items * 6, 40_000)))
        recs, scores = self.model.recommend(
            user_id, user_items, N=request_n, filter_already_liked_items=True
        )
        recs = np.asarray(recs, dtype=np.int64)
        scores = np.asarray(scores, dtype=np.float64)
        smin, smax = float(scores.min()), float(scores.max())
        w = self.train_popularity_blend
        out: list[tuple[int, float]] = []
        for i, s in zip(recs, scores):
            ii = int(i)
            if ii in items_to_ignore:
                continue
            s_norm = (float(s) - smin) / (smax - smin + 1e-12)
            p_norm = float(self._pop_norm[ii])
            combined = (1.0 - w) * s_norm + w * p_norm
            out.append((ii, combined))
        out.sort(key=lambda x: -x[1])
        return out[:n_items]
