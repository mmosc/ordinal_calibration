"""RecBole wrapper for BPR, ItemKNN, and DMF (DeepMF)."""
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

_RECBOLE_KEEP_LAST_RUNS = 5  # prune log_tensorboard/ and saved/ under cwd

import numpy as np
from scipy.sparse import csr_matrix

if not hasattr(np, "float"):
    np.float = np.float64  # type: ignore[attr-defined]
if not hasattr(np, "float_"):
    np.float_ = np.float64  # type: ignore[attr-defined]
if not hasattr(np, "complex"):
    np.complex = np.complex128  # type: ignore[attr-defined]
if not hasattr(np, "complex_"):
    np.complex_ = np.complex128  # type: ignore[attr-defined]
if not hasattr(np, "unicode_"):
    np.unicode_ = np.str_  # type: ignore[attr-defined]
if not hasattr(np, "unicode"):
    np.unicode = np.str_  # type: ignore[attr-defined]

from recbole.config import Config  # type: ignore[import-untyped]
from recbole.data import create_dataset, data_preparation  # type: ignore[import-untyped]
from recbole.data.interaction import Interaction  # type: ignore[import-untyped]
from recbole.model.general_recommender.bpr import BPR as RecBoleBPR  # type: ignore[import-untyped]
from recbole.model.general_recommender.dmf import DMF as RecBoleDMF  # type: ignore[import-untyped]
from recbole.model.general_recommender.itemknn import ItemKNN as RecBoleItemKNN  # type: ignore[import-untyped]
from recbole.trainer import Trainer  # type: ignore[import-untyped]
from recbole.utils import init_seed  # type: ignore[import-untyped]
from recbole.utils.case_study import full_sort_topk  # type: ignore[import-untyped]
import torch  # type: ignore[import-untyped]


def _matrix_to_inter_file(train_matrix, inter_path, include_rating=True, implicit_threshold=None):
    train_matrix = csr_matrix(train_matrix)
    rows, cols = train_matrix.nonzero()
    ratings = np.array(train_matrix[rows, cols].flat, dtype=np.float64)
    if implicit_threshold is not None:
        keep = ratings >= implicit_threshold
        rows, cols, ratings = rows[keep], cols[keep], np.ones(keep.sum(), dtype=np.float64)
    os.makedirs(inter_path.parent, exist_ok=True)
    with open(inter_path, "w") as f:
        if include_rating:
            f.write("user_id:token\titem_id:token\trating:float\n")
            for u, i, r in zip(rows, cols, ratings):
                f.write(f"{u}\t{i}\t{r}\n")
        else:
            f.write("user_id:token\titem_id:token\n")
            for u, i in zip(rows, cols):
                f.write(f"{u}\t{i}\n")


def _get_recbole_config(model_name, dataset_name, data_path, params):
    base = {
        "data_path": str(data_path),
        "dataset": dataset_name,
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "RATING_FIELD": "rating",
        "load_col": {"inter": ["user_id", "item_id", "rating"]},
        "eval_args": {
            "split": {"RS": [1.0, 0.0, 0.0]},
            "group_by": "user",
            "order": "RO",
            "mode": "full",
        },
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "seed": params.get("random_state", 42),
        "reproducibility": True,
        "show_progress_bar": True,
        "checkpoint_dir": "saved",
    }
    if model_name.upper() == "BPR":
        base.update({
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "load_col": {"inter": ["user_id", "item_id"]},
        })
        base.pop("RATING_FIELD", None)
        base.update({
            "embedding_size": params.get("n_factors", 128),
            "train_epoch": params.get("n_iterations", 400),
            "train_batch_size": params.get("train_batch_size", 4096),
            "eval_batch_size": params.get("eval_batch_size", 4096),
            "learning_rate": params.get("learning_rate", 5.18e-05),
            "reg_weight": params.get("regularization", 0.09),
            "train_neg_sample_args": {
                "distribution": "uniform",
                "sample_num": 1,
                "alpha": 1.0,
                "dynamic": False,
                "candidate_num": 0,
            },
        })
    elif model_name.upper() == "ITEMKNN":
        base.update({
            "k": params.get("k", 350),
            "similarity": params.get("similarity", "cosine").upper(),
        })
    elif model_name.upper() == "DMF":
        hu = params.get("hidden_units", (256, 256))
        if isinstance(hu, str):
            hu = tuple(int(x.strip()) for x in hu.split(","))
        hu_list = list(hu)
        emb = params.get("n_factors", 256)
        base.update({
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "load_col": {"inter": ["user_id", "item_id"]},
        })
        base.pop("RATING_FIELD", None)
        base.update({
            "user_embedding_size": emb,
            "item_embedding_size": emb,
            "user_hidden_size_list": hu_list,
            "item_hidden_size_list": hu_list,
            "inter_matrix_type": params.get("inter_matrix_type", "01"),
            "train_epoch": params.get("n_iterations", 300),
            "learning_rate": params.get("learning_rate", 0.0001),
            "train_batch_size": params.get("train_batch_size", 4096),
            "eval_batch_size": params.get("eval_batch_size", 4096),
        })
    return base


def _prune_log_tensorboard(*, max_runs: int = _RECBOLE_KEEP_LAST_RUNS) -> None:
    if max_runs <= 0:
        return
    root = Path.cwd() / "log_tensorboard"
    if not root.is_dir():
        return
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if not subdirs:
        return
    subdirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    keep_before = max(0, max_runs - 1)
    for stale in subdirs[keep_before:]:
        shutil.rmtree(stale, ignore_errors=True)


def _prune_recbole_saved(*, max_runs: int = _RECBOLE_KEEP_LAST_RUNS) -> None:
    if max_runs <= 0:
        return
    root = Path.cwd() / "saved"
    if not root.is_dir():
        return
    for p in root.iterdir():
        if p.is_file() and p.suffix.lower() == ".pth" and "temp" in p.name.lower():
            try:
                p.unlink()
            except OSError:
                pass
    files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".pth"]
    if not files:
        return
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    keep_before = max(0, max_runs - 1)
    for stale in files[keep_before:]:
        try:
            stale.unlink()
        except OSError:
            pass


class RecBoleWrapper:
    def __init__(self, model_name, params=None):
        self.model_name = model_name.upper()
        if self.model_name == "DEEPMF":
            self._recbole_model_name = "DMF"
        elif self.model_name == "ITEMKNN":
            self._recbole_model_name = "ItemKNN"
        else:
            self._recbole_model_name = self.model_name
        self.params = params or {}
        self._temp_dir = None
        self._config = None
        self._dataset = None
        self._model = None
        self._train_data = None
        self._n_users = self._n_items = None
        self._for_implicit_feedback = False

    def fit(self, ratings_matrix, *, for_implicit_feedback: bool = False):
        if not isinstance(ratings_matrix, csr_matrix):
            ratings_matrix = csr_matrix(ratings_matrix)
        self._n_users, self._n_items = ratings_matrix.shape
        self._temp_dir = Path(tempfile.mkdtemp(prefix="recbole_baseline_"))
        dataset_name = "baseline"
        dataset_dir = self._temp_dir / dataset_name
        inter_path = dataset_dir / f"{dataset_name}.inter"
        is_implicit_only = self._recbole_model_name.upper() in ("DMF", "BPR")
        include_rating = not is_implicit_only
        if self._recbole_model_name.upper() == "BPR":
            # MovieLens: stars >= 3; implicit play counts: keep all positives
            implicit_threshold = None if for_implicit_feedback else 3
        else:
            implicit_threshold = None
        _matrix_to_inter_file(
            ratings_matrix, inter_path,
            include_rating=include_rating,
            implicit_threshold=implicit_threshold,
        )
        config_dict = _get_recbole_config(
            self._recbole_model_name, dataset_name, self._temp_dir, self.params
        )
        _argv = sys.argv
        try:
            sys.argv = [""]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FutureWarning)
                self._config = Config(model=self._recbole_model_name, dataset=dataset_name, config_dict=config_dict)
                init_seed(self._config["seed"], self._config["reproducibility"])
                self._dataset = create_dataset(self._config)
                self._train_data, valid_data, test_data = data_preparation(self._config, self._dataset)
                if self._recbole_model_name.upper() == "BPR":
                    model_cls = RecBoleBPR
                elif self._recbole_model_name.upper() == "ITEMKNN":
                    model_cls = RecBoleItemKNN
                elif self._recbole_model_name.upper() == "DMF":
                    model_cls = RecBoleDMF
                else:
                    raise ValueError(f"Unsupported RecBole model: {self._recbole_model_name}")
                self._model = model_cls(self._config, self._dataset).to(self._config["device"])
                n_epochs = getattr(self._config, "train_epoch", 300)
                print(f"  RecBole training: {n_epochs} epochs (progress bar below)")
                _prune_log_tensorboard()
                _prune_recbole_saved()
                trainer = Trainer(self._config, self._model)
                try:
                    trainer.fit(self._train_data, valid_data, test_data, show_progress_bar=True)
                except TypeError:
                    trainer.fit(self._train_data, valid_data, test_data, show_progress=True)
        finally:
            sys.argv = _argv
        self._for_implicit_feedback = bool(for_implicit_feedback)
        return self

    def recommend(self, user_idx, n_items=10, items_to_ignore=None):
        if items_to_ignore is None:
            items_to_ignore = set()
        if self._model is None:
            raise ValueError("Model must be fitted before recommendation")
        uid_field = self._dataset.uid_field
        iid_field = self._dataset.iid_field
        try:
            internal_uid = self._dataset.token2id(uid_field, [str(user_idx)])
        except Exception:
            internal_uid = self._dataset.token2id(uid_field, [user_idx])
        if internal_uid is None:
            return []
        if hasattr(internal_uid, "__len__") and len(internal_uid) > 0:
            internal_uid = internal_uid[0]
        if hasattr(internal_uid, "item"):
            internal_uid = internal_uid.item()
        uid_series = np.array([internal_uid], dtype=np.int64)
        ignore_n = len(items_to_ignore)
        if self._for_implicit_feedback:
            # Score extra candidates so enough unseen items remain after filtering train history
            k = min(
                self._n_items,
                max(
                    n_items + ignore_n + 2000,
                    min(120_000, n_items * 12 + ignore_n + 8000),
                    8000,
                ),
            )
        else:
            k = min(self._n_items, max(n_items * 3, n_items + ignore_n + 100))
        try:
            topk_score, topk_iid = full_sort_topk(
                uid_series, self._model, self._dataset, k=k, device=self._config["device"]
            )
        except (TypeError, AttributeError):
            try:
                topk_score, topk_iid = full_sort_topk(
                    uid_series, self._model, self._dataset, k=k,
                )
            except Exception:
                topk_score, topk_iid = self._full_sort_topk_fallback(uid_series, k)
        topk_score = topk_score.detach().cpu().numpy().flatten()
        topk_iid = topk_iid.detach().cpu().numpy().flatten()
        out = []
        for idx in range(len(topk_iid)):
            iid = topk_iid[idx]
            try:
                token = self._dataset.id2token(iid_field, iid)
            except Exception:
                token = iid
            try:
                item_idx = int(token)
            except (ValueError, TypeError):
                item_idx = int(iid)
            if item_idx in items_to_ignore:
                continue
            out.append((item_idx, float(topk_score[idx])))
            if len(out) >= n_items:
                break
        return out

    def _full_sort_topk_fallback(self, uid_series, k):
        device = self._config["device"]
        uid = int(uid_series[0])
        uid_field = self._dataset.uid_field
        iid_field = self._dataset.iid_field
        token_list = [str(i) for i in range(self._n_items)]
        try:
            iid_internal = self._dataset.token2id(iid_field, token_list)
        except Exception:
            iid_internal = np.arange(1, self._n_items + 1)
        if hasattr(iid_internal, "tolist"):
            iid_internal = iid_internal.tolist()
        batch_size = 512
        all_scores = []
        for start in range(0, len(iid_internal), batch_size):
            batch_iid = iid_internal[start : start + batch_size]
            batch_uid = [uid] * len(batch_iid)
            batch_uid_t = torch.tensor(batch_uid, device=device, dtype=torch.long)
            batch_iid_t = torch.tensor(batch_iid, device=device, dtype=torch.long)
            inter = Interaction({uid_field: batch_uid_t, iid_field: batch_iid_t})
            try:
                scores = self._model.predict(inter)
            except Exception:
                scores = torch.zeros(len(batch_iid), device=device)
            all_scores.append(scores.detach().cpu().numpy())
        scores = np.concatenate(all_scores)
        top_idx = np.argsort(scores)[::-1][:k]
        topk_score = torch.tensor(scores[top_idx].tolist())
        topk_iid = torch.tensor([iid_internal[i] for i in top_idx])
        return topk_score, topk_iid
