"""Reusable implementation of the reporting protocol of manuscript Section 6.1.

Every function here is pure with respect to the Moreira benchmark: nothing reads
``dataset/``, ``data_cache/`` or ``results/``. A user supplies arrays
``(X, y_malware, batch_label, family_label)`` — or already-computed scores — and
gets back the measurements the manuscript asks for:

* :func:`benign_batch_separability`  — benign-only collection-batch AUROC with a
  label-permutation null (the T5 / P6.1b test; estimator identical to
  ``experiments/rq3_batch_null_and_debug_ablation._clf``, asserted by
  ``tests/test_audit.py``).
* :func:`per_family_auroc`            — the distribution behind "per-family AUROC"
  (pooled, median, macro, worst, fraction below 0.9 and 0.5; T11 convention: each
  family against the SAME benign test rows).
* :func:`threshold_decomposition`     — MCC at the deployed threshold vs an oracle
  shared threshold vs oracle per-family thresholds (T15 convention; the oracles
  read the labels and are upper bounds, never deployable).
* :func:`matched_random_removal_null` — the size- and block-matched random-removal
  null used to read any feature-ablation result (T10 / T16 logic).
* :func:`lofo_vs_holdout_gap`         — paired LOFO-minus-holdout gap per (view, model).
* :func:`leave_k_families_out_rounds` — the training-only comparator that holds out as many
  families as the test (T1 / T35 logic; rounds identical to
  ``experiments/rq2_leave_k_families_out.lkfo_rounds``, asserted by ``tests/test_audit.py``).
* :func:`row_signatures` / :func:`duplicate_vectors` — exact-duplicate feature vectors and
  all-zero rows, within and across the split (T29 integrity table).
* :func:`subgroup_rates`              — recall and FPR on row subgroups (rows seen in training,
  all-zero rows), with their malware and benign denominators.
* :func:`benign_source_composition` / :func:`within_source_batch_separability` — where each
  batch's benign files come from, and the benign-only batch test repeated within one source
  (T35 / T36 logic).
* :func:`test_access_log`             — an append-only manifest for every analysis
  that touches a held-out split of the user's own dataset (same schema as
  ``results/m3_posthoc/manifest.json``).

Conventions shared with the manuscript: MCC/recall/FPR are computed at a caller-
supplied decision threshold (default rule = 0.5 on probabilities, 0 on margins);
AUROC is pooled unless stated; permutation p-values are ``(1 + #{null >= obs}) /
(1 + n_perm)``; random-removal p-values are one-sided ``(1 + #{null <= obs}) /
(1 + n_draws)``.
"""
from __future__ import annotations

import functools
import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

logger = logging.getLogger(__name__)

__all__ = [
    "batch_estimator",
    "benign_batch_separability",
    "per_family_auroc",
    "threshold_decomposition",
    "matched_random_removal_null",
    "lofo_vs_holdout_gap",
    "leave_k_families_out_rounds",
    "row_signatures",
    "zero_rows",
    "duplicate_vectors",
    "subgroup_rates",
    "benign_source_composition",
    "within_source_batch_separability",
    "test_access_log",
]


# --------------------------------------------------------------------------- batch test
def batch_estimator(name: str, seed: int = 0):
    """The two batch classifiers of the manuscript (Table 4).

    ``rf``: 300 trees, sqrt features, balanced class weight, single thread.
    ``logreg``: MaxAbs scaling then L2 logistic regression (C = 1, balanced).
    Identical to ``experiments/rq3_batch_null_and_debug_ablation._clf``.
    """
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed,
                                      n_jobs=1, class_weight="balanced")
    if name == "logreg":
        return make_pipeline(MaxAbsScaler(), LogisticRegression(penalty="l2", C=1.0, max_iter=5000,
                                                                class_weight="balanced", random_state=seed))
    raise ValueError(f"unknown batch classifier {name!r}; expected 'rf' or 'logreg'")


def _cv_probs(name: str, X, y: np.ndarray, seed: int) -> np.ndarray:
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(batch_estimator(name, seed), X, y, cv=cv, method="predict_proba")[:, 1]


def benign_batch_separability(
    X_benign,
    batch: np.ndarray,
    n_perm: int = 200,
    seed: int = 0,
    models: Sequence[str] = ("rf", "logreg"),
    n_jobs: int = 1,
    return_probs: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Can a classifier tell which collection batch a BENIGN file came from?

    Parameters
    ----------
    X_benign : array or sparse matrix, shape (n_benign, n_features)
        Benign rows only. Passing any malware row is a protocol violation: the
        test must not see a class label.
    batch : array of {0, 1}, shape (n_benign,)
        Collection batch (e.g. 0 = training build, 1 = test build; or two time windows).
    n_perm : int
        Label permutations for the null (0 = point estimate only). Permutations are
        drawn from ``numpy.random.default_rng(seed)`` so the first k are the same for
        any n_perm >= k.
    Returns one row per model: observed_auroc, n_perm, null_mean, null_sd, null_p95,
    null_max, p_perm. With ``return_probs`` also the cross-validated probabilities
    (for bootstrap intervals; see ``experiments/stats_bootstrap_intervals.py``).
    """
    from joblib import Parallel, delayed

    y = np.asarray(batch).astype(int)
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("batch must be binary {0, 1}")
    X = X_benign.astype(np.float64) if not sparse.issparse(X_benign) else sparse.csr_matrix(X_benign).astype(np.float64)
    rows, probs = [], {}
    for name in models:
        p = _cv_probs(name, X, y, seed)
        obs = float(roc_auc_score(y, p))
        probs[name] = p
        row: dict[str, Any] = {"classifier": name, "observed_auroc": obs, "n_perm": int(n_perm),
                               "n_batch0": int((y == 0).sum()), "n_batch1": int((y == 1).sum())}
        if n_perm > 0:
            rng = np.random.default_rng(seed)
            perms = [rng.permutation(y) for _ in range(n_perm)]
            nulls = np.asarray(Parallel(n_jobs=n_jobs)(
                delayed(lambda pm: float(roc_auc_score(pm, _cv_probs(name, X, pm, seed))))(pm) for pm in perms))
            row.update({"null_mean": float(nulls.mean()), "null_sd": float(nulls.std()),
                        "null_p95": float(np.quantile(nulls, 0.95)), "null_max": float(nulls.max()),
                        "p_perm": float((1 + (nulls >= obs).sum()) / (n_perm + 1))})
        rows.append(row)
        logger.info("batch separability %s: AUROC %.3f%s", name, obs,
                    f", p = {row['p_perm']:.4f}" if n_perm else "")
    out = pd.DataFrame(rows)
    return (out, probs) if return_probs else out


# --------------------------------------------------------------------------- per-family AUROC
def per_family_auroc(
    y: np.ndarray,
    scores: np.ndarray,
    family: np.ndarray,
    benign_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Per-family AUROC: each malware family against the SAME benign rows.

    ``family`` is only read for malware rows (``y == 1``); benign rows may carry
    any placeholder. ``benign_mask`` defaults to ``y == 0``.

    Returns ``(table, summary)``: one row per family (n, auroc) and a dict with
    pooled AUROC, median / macro (mean) / worst per-family AUROC, and the fraction
    of families below 0.9 and below 0.5.
    """
    y = np.asarray(y).astype(int); s = np.asarray(scores, dtype=float); fam = np.asarray(family)
    benign = (y == 0) if benign_mask is None else np.asarray(benign_mask, bool)
    s_ben = s[benign]
    rows = []
    for f in np.unique(fam[y == 1]):
        s_f = s[(y == 1) & (fam == f)]
        yy = np.r_[np.zeros(len(s_ben)), np.ones(len(s_f))]
        rows.append({"family": f, "n": int(len(s_f)), "auroc": float(roc_auc_score(yy, np.r_[s_ben, s_f]))})
    tab = pd.DataFrame(rows)
    a = tab["auroc"].to_numpy()
    summary = {
        "pooled_auroc": float(roc_auc_score(y, s)),
        "family_median_auroc": float(np.median(a)),
        "family_macro_auroc": float(a.mean()),
        "family_worst_auroc": float(a.min()),
        "frac_families_below_0.9": float((a < 0.9).mean()),
        "frac_families_below_0.5": float((a < 0.5).mean()),
        "n_families": int(len(a)),
    }
    return tab, summary


# --------------------------------------------------------------------------- thresholds
def _best_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Threshold maximising MCC on these labels — an ORACLE, it reads ``y`` (T15)."""
    cand = np.unique(s)
    if len(cand) > 400:
        cand = np.quantile(s, np.linspace(0, 1, 400))
    best_t, best_m = float(cand[0]), -2.0
    for t in cand:
        m = matthews_corrcoef(y, (s >= t).astype(int))
        if m > best_m:
            best_t, best_m = float(t), float(m)
    return best_t, best_m


def _at_threshold(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, float]:
    p = (s >= t).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    return {"mcc": float(matthews_corrcoef(y, p)) if len(np.unique(p)) > 1 or len(np.unique(y)) > 1 else 0.0,
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan")}


def threshold_decomposition(
    y: np.ndarray,
    scores: np.ndarray,
    family: np.ndarray,
    deployed_threshold: float,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Separate "the threshold is misplaced" from "no single threshold fits all families".

    Returns ``(summary, per_family)`` where summary holds
    ``mcc_deployed`` (the operating point actually used), ``mcc_oracle_shared``
    (one threshold chosen on the labels — an upper bound), ``calibration_gain``
    (their difference), and ``median_family_gain`` (median over families of
    MCC at the family's own oracle threshold minus MCC at the deployed one; each
    family is scored against all benign rows, as in T15). Both oracles read the
    test labels and are reported as bounds, never as achievable performance.
    """
    y = np.asarray(y).astype(int); s = np.asarray(scores, dtype=float); fam = np.asarray(family)
    dep = _at_threshold(y, s, deployed_threshold)
    t_orc, m_orc = _best_threshold(y, s)
    s_ben = s[y == 0]
    rows = []
    for f in np.unique(fam[y == 1]):
        s_f = s[(y == 1) & (fam == f)]
        yy = np.r_[np.ones(len(s_f)), np.zeros(len(s_ben))]; ss = np.r_[s_f, s_ben]
        m_dep = _at_threshold(yy, ss, deployed_threshold)["mcc"]
        t_own, m_own = _best_threshold(yy, ss)
        rows.append({"family": f, "n": int(len(s_f)), "mcc_deployed": m_dep, "mcc_own_threshold": m_own,
                     "delta_own_minus_deployed": m_own - m_dep, "thr_own": t_own})
    per_family = pd.DataFrame(rows)
    summary = {
        "thr_deployed": float(deployed_threshold), "mcc_deployed": dep["mcc"], "recall_deployed": dep["recall"],
        "fpr_deployed": dep["fpr"], "thr_oracle_shared": t_orc, "mcc_oracle_shared": m_orc,
        "calibration_gain": m_orc - dep["mcc"],
        "median_family_gain": float(per_family["delta_own_minus_deployed"].median()) if len(per_family) else float("nan"),
    }
    return summary, per_family


def recover_threshold(scores: np.ndarray, y_pred: np.ndarray) -> float:
    """The operating point behind frozen binary predictions (midpoint between the
    highest negative and the lowest positive score) — T15 ``recover_threshold``."""
    s = np.asarray(scores, float); p = np.asarray(y_pred).astype(int)
    pos, neg = s[p == 1], s[p == 0]
    if len(pos) == 0:
        return float(neg.max()) + 1e-9
    if len(neg) == 0:
        return float(pos.min())
    return (float(pos.min()) + float(neg.max())) / 2.0


# --------------------------------------------------------------------------- random-removal null
def matched_random_removal_null(
    fit_eval_fn: Callable[[np.ndarray], float],
    columns: Sequence[str],
    removed_cols: Sequence[str],
    n_draws: int,
    seed: int,
    blocks: Mapping[str, str] | Callable[[str], str] | None = None,
    match: str = "block",
    eligible: np.ndarray | None = None,
    document_frequency: np.ndarray | None = None,
    n_neighbours: int = 20,
    observed: float | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Is an ablation drop distinguishable from dropping the same number of random columns?

    Parameters
    ----------
    fit_eval_fn : callable(kept_indices) -> float
        Fits and evaluates the pipeline on the given column indices and returns the
        statistic (e.g. holdout MCC). Called once for the observed removal (unless
        ``observed`` is given) and once per draw.
    columns : sequence of column names; removed_cols : names the ablation removed.
    blocks : mapping name -> block (or callable) used when ``match="block"``: each draw
        removes the same number of columns from each block as the real removal did
        (T10 "uniform within block"). ``match="df"`` additionally picks, for every
        removed column, one of the ``n_neighbours`` columns of the same block with the
        closest training document frequency (T10 "df_matched"); requires
        ``document_frequency``. ``match="none"`` samples uniformly over all eligible columns.
    eligible : boolean mask of columns that may be drawn (default: all columns that are
        not in ``removed_cols``; callers should also exclude constant columns).

    Returns ``(summary, draws)``: summary has observed, n_draws, null median / 5th /
    95th percentile / min / max and the one-sided ``p_perm = (1 + #{null <= observed})
    / (1 + n_draws)``.
    """
    cols = np.asarray(list(columns)); removed = set(map(str, removed_cols))
    idx_all = np.arange(len(cols))
    removed_idx = np.flatnonzero(np.isin(cols, list(removed)))
    if len(removed_idx) != len(removed):
        raise ValueError("some removed_cols are not in columns")
    if observed is None:
        observed = float(fit_eval_fn(np.setdiff1d(idx_all, removed_idx)))
    elig = np.ones(len(cols), bool) if eligible is None else np.asarray(eligible, bool).copy()
    elig[removed_idx] = False
    if blocks is None:
        block_of = np.array(["all"] * len(cols))
    elif callable(blocks):
        block_of = np.array([blocks(str(c)) for c in cols])
    else:
        block_of = np.array([blocks[str(c)] for c in cols])
    per_block: dict[str, int] = {}
    for i in removed_idx:
        per_block[block_of[i]] = per_block.get(block_of[i], 0) + 1
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_draws):
        if match == "none":
            drop = rng.choice(np.flatnonzero(elig), len(removed_idx), replace=False)
        elif match == "block":
            drop = np.concatenate([rng.choice(np.flatnonzero(elig & (block_of == b)), n, replace=False)
                                   for b, n in per_block.items()])
        elif match == "df":
            if document_frequency is None:
                raise ValueError("match='df' needs document_frequency")
            df = np.asarray(document_frequency, float); taken: list[int] = []
            for i in removed_idx:
                cand = np.flatnonzero(elig & (block_of == block_of[i]) & ~np.isin(idx_all, taken))
                near = cand[np.argsort(np.abs(df[cand] - df[i]))[:n_neighbours]]
                taken.append(int(rng.choice(near)))
            drop = np.asarray(taken)
        else:
            raise ValueError("match must be 'block', 'df' or 'none'")
        stat = float(fit_eval_fn(np.setdiff1d(idx_all, drop)))
        rows.append({"draw": d, "statistic": stat, "dropped": ";".join(map(str, cols[drop]))})
    draws = pd.DataFrame(rows)
    null = draws["statistic"].to_numpy()
    summary = {"observed": observed, "n_removed": int(len(removed_idx)), "n_draws": int(n_draws), "match": match,
               "null_median": float(np.median(null)), "null_p05": float(np.quantile(null, 0.05)),
               "null_p95": float(np.quantile(null, 0.95)), "null_min": float(null.min()), "null_max": float(null.max()),
               "p_perm": float((1 + (null <= observed).sum()) / (1 + n_draws))}
    return summary, draws


# --------------------------------------------------------------------------- LOFO vs holdout
def lofo_vs_holdout_gap(
    lofo: pd.DataFrame,
    holdout: pd.DataFrame,
    keys: Sequence[str] = ("view", "model"),
    metrics: Sequence[str] = ("mcc", "auroc"),
) -> pd.DataFrame:
    """Paired gap (LOFO minus holdout) per key combination.

    Both tables must carry the key columns and the metric columns already aggregated
    (e.g. median over folds / seeds). Returns one row per key with ``<m>_lofo``,
    ``<m>_holdout`` and ``gap_<m>`` for every metric, plus a final ``__median__`` row.
    """
    keys = list(keys)
    a = lofo[keys + list(metrics)].rename(columns={m: f"{m}_lofo" for m in metrics})
    b = holdout[keys + list(metrics)].rename(columns={m: f"{m}_holdout" for m in metrics})
    g = a.merge(b, on=keys, how="inner")
    for m in metrics:
        g[f"gap_{m}"] = g[f"{m}_lofo"] - g[f"{m}_holdout"]
    med = {k: "__median__" for k in keys}
    med.update({c: float(g[c].median()) for c in g.columns if c not in keys})
    return pd.concat([g, pd.DataFrame([med])], ignore_index=True)


# --------------------------------------------------------------------------- leave-k-families-out
def leave_k_families_out_rounds(
    y: np.ndarray,
    family: np.ndarray,
    k: int,
    n_iter: int = 20,
    n_benign_folds: int = 5,
    seed: int = 0,
):
    """Training-only folds that hold out ``k`` malware families at once (T1 design).

    Use it on the TRAINING batch only. Each round holds out every malware row of ``k``
    families together with one of ``n_benign_folds`` benign folds (``KFold(shuffle,
    random_state=seed)``), so ``k`` new families share one decision rule, as they do in
    a family-disjoint test. ``k = 1`` iterates over all families (leave-one-family-out);
    ``k > 1`` draws ``n_iter`` family sets, set ``it`` from ``default_rng(1000 * k + it)``.
    Matching ``k`` to the number of test families gives the comparator of manuscript
    Section 5.2 (k = 15 there).

    Yields ``(k, iter, benign_fold, held_families, train_idx, test_idx)`` with indices
    into ``y``, in the same order as ``experiments/rq2_leave_k_families_out.lkfo_rounds``.
    """
    y = np.asarray(y); family = np.asarray(family)
    families = sorted(np.unique(family[y == 1]).tolist())
    if not 1 <= k < len(families):
        raise ValueError(f"k = {k} must be at least 1 and below the {len(families)} training families")
    benign_idx = np.where(y == 0)[0]
    benign_folds = list(KFold(n_splits=n_benign_folds, shuffle=True, random_state=seed).split(benign_idx))
    if k == 1:
        draws = [[f] for f in families]
    else:
        draws = [sorted(np.random.default_rng(1000 * k + it).choice(families, size=k, replace=False).tolist())
                 for it in range(n_iter)]
    for it, held in enumerate(draws):
        held_mask = np.isin(family, held) & (y == 1)
        mal_test = np.where(held_mask)[0]; mal_train = np.where((y == 1) & ~held_mask)[0]
        for g, (tr_pos, te_pos) in enumerate(benign_folds):
            yield (k, it, g, held, np.concatenate([benign_idx[tr_pos], mal_train]),
                   np.concatenate([benign_idx[te_pos], mal_test]))


# --------------------------------------------------------------------------- duplicates, empty rows
def row_signatures(X) -> np.ndarray:
    """One hash per row of the exact feature vector (T29 ``signatures``): equal vectors,
    equal signature. Sparse rows hash their column indices and values."""
    X = sparse.csr_matrix(X) if sparse.issparse(X) else np.ascontiguousarray(X)
    out = []
    for i in range(X.shape[0]):
        if sparse.issparse(X):
            a, b = X.indptr[i], X.indptr[i + 1]
            key = X.indices[a:b].tobytes() + b"|" + X.data[a:b].astype(np.float64).tobytes()
        else:
            key = X[i].astype(np.float64).tobytes()
        out.append(hashlib.blake2b(key, digest_size=16).hexdigest())
    return np.asarray(out)


def zero_rows(X) -> np.ndarray:
    """Rows whose features are all zero (e.g. no import recovered)."""
    if sparse.issparse(X):
        return np.diff(sparse.csr_matrix(X).indptr) == 0
    return ~np.asarray(X).any(axis=1)


def duplicate_vectors(
    X,
    batch: np.ndarray,
    y: np.ndarray,
    family: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Exact-duplicate feature vectors within and across the split (T29 integrity table).

    Descriptive: nothing is fitted. Returns ``(summary, seen_in_batch0)``. ``summary``
    has the T29 columns (unique signatures, rows in duplicate clusters, all-zero rows,
    clusters spanning the split, held-out rows whose vector also occurs in the training
    batch by class, clusters spanning labels, families and benign batches; with
    ``family``, the share of training malware rows whose vector occurs in another
    training family, which inflates LOFO). ``seen_in_batch0`` marks every row whose
    vector occurs in the training batch (always true for batch-0 rows).
    """
    sig = row_signatures(X)
    split = np.asarray(batch).astype(int); y = np.asarray(y).astype(int)
    fam = np.asarray(family) if family is not None else np.zeros(len(y), int)
    df = pd.DataFrame({"sig": sig, "split": split, "y": y, "fam": fam})
    g = df.groupby("sig")
    size = g.size()
    span_split = g.split.nunique() > 1
    span_label = g.y.nunique() > 1
    te_rows = df[df.split == 1]
    tr_sigs = set(df[df.split == 0].sig)
    summary: dict[str, float] = {
        "rows": len(df), "unique_signatures": int(len(size)), "pct_unique_rows": 100.0 * len(size) / len(df),
        "rows_in_dup_clusters": int(size[size >= 2].sum()), "dup_clusters": int((size >= 2).sum()),
        "largest_cluster": int(size.max()), "all_zero_rows": int(zero_rows(X).sum()),
        "clusters_span_train_test": int(span_split.sum()),
        "test_rows_seen_in_train": int(te_rows.sig.isin(tr_sigs).sum()),
        "test_rw_rows_seen_in_train": int(te_rows[te_rows.y == 1].sig.isin(tr_sigs).sum()),
        "test_bn_rows_seen_in_train": int(te_rows[te_rows.y == 0].sig.isin(tr_sigs).sum()),
        "clusters_span_labels": int(span_label.sum()),
        "rows_in_mixed_label_clusters": int(df.sig.map(span_label).sum()),
        "clusters_span_benign_batches": int((df[df.y == 0].groupby("sig").split.nunique() > 1).sum()),
    }
    if family is not None:
        summary["clusters_span_rw_families"] = int((df[df.y == 1].groupby("sig").fam.nunique() > 1).sum())
        tr_rw = df[(df.split == 0) & (df.y == 1)]
        other = tr_rw.sig.map(tr_rw.groupby("sig").fam.nunique()) > 1
        summary["pct_train_rw_sig_in_other_train_family"] = 100.0 * float(other.mean()) if len(other) else float("nan")
    return summary, df.sig.isin(tr_sigs).to_numpy()


def subgroup_rates(y: np.ndarray, y_pred: np.ndarray, groups: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Recall and FPR at the deployed decision on each row subgroup, with denominators.

    ``groups`` maps a name to a boolean mask over the rows (e.g. held-out rows whose
    vector occurs in training, and the rest; all-zero rows). A rate is NaN when its
    denominator is zero; report it with ``n_malware`` / ``n_benign``, never alone.
    """
    y = np.asarray(y).astype(int); p = np.asarray(y_pred).astype(int)
    rows = []
    for name, mask in groups.items():
        m = np.asarray(mask, bool)
        mal, ben = m & (y == 1), m & (y == 0)
        rows.append({"group": name, "n_malware": int(mal.sum()), "n_benign": int(ben.sum()),
                     "recall": float(p[mal].mean()) if mal.any() else float("nan"),
                     "fpr": float(p[ben].mean()) if ben.any() else float("nan")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- benign sources
def benign_source_composition(source: np.ndarray, batch: np.ndarray) -> pd.DataFrame:
    """Where each batch's benign files come from: one row per (source, batch) with the
    count and the share of that batch's benign rows. Pass benign rows only."""
    df = pd.DataFrame({"source": np.asarray(source).astype(str), "batch": np.asarray(batch).astype(int)})
    out = df.groupby(["source", "batch"]).size().rename("n").reset_index()
    out["share_of_batch"] = out.n / out.batch.map(df.batch.value_counts())
    return out


def within_source_batch_separability(
    X_benign,
    batch: np.ndarray,
    source: np.ndarray,
    min_per_side: int = 10,
    **kwargs,
) -> pd.DataFrame:
    """The benign-only batch test repeated within each benign source (T36 design).

    A pooled benign-only AUROC can reflect a different mix of sources in the two
    batches rather than a collection difference within a source. For each source with
    at least ``min_per_side`` rows in both batches, :func:`benign_batch_separability`
    runs on that source's rows only (``kwargs`` are passed on: ``n_perm``, ``seed``,
    ``models``, ``n_jobs``). Sources below the minimum get one row with
    ``skipped = True``. Pass benign rows only.
    """
    b = np.asarray(batch).astype(int); src = np.asarray(source).astype(str)
    X = sparse.csr_matrix(X_benign) if sparse.issparse(X_benign) else np.asarray(X_benign)
    frames = []
    for so in sorted(np.unique(src)):
        keep = np.flatnonzero(src == so)
        n0, n1 = int((b[keep] == 0).sum()), int((b[keep] == 1).sum())
        if min(n0, n1) < min_per_side:
            frames.append(pd.DataFrame([{"source": so, "n_batch0": n0, "n_batch1": n1, "skipped": True}]))
            continue
        res = benign_batch_separability(X[keep], b[keep], **kwargs)
        frames.append(res.assign(source=so, skipped=False))
    out = pd.concat(frames, ignore_index=True)
    return out[["source"] + [c for c in out.columns if c != "source"]]


# --------------------------------------------------------------------------- access log
def test_access_log(path: str | Path) -> Callable[..., None]:
    """Return a ``record(name, purpose, config_used, outputs, notes="")`` function that
    appends to the manifest at ``path`` (e.g. ``results/<dataset>/manifest.json``),
    with the schema and append-only semantics of :func:`effdim.posthoc.record`."""
    from effdim.posthoc import record

    return functools.partial(record, manifest_path=Path(path))
