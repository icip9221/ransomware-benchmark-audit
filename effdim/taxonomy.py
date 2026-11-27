"""Column taxonomy (RQ1) — DIAGNOSTIC ONLY.

This module is one of the two places in the codebase allowed to read
``X_test`` (the other is ``OracleASelector`` in ``filters.py``, added in
Phase 3). It classifies every column into one of four classes by comparing
train- and test-variance, purely for description and as an oracle upper
bound. Never use its output to select columns for a model that is then
evaluated on test data — see the study protocol Sec 3.1 and 4.6.
"""
from __future__ import annotations

import logging
from enum import Enum

import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)


class ColumnClass(str, Enum):
    """Four-way taxonomy of a column by (train variance, test variance).

    ``classify()`` below stores ``.value`` (plain ``str``) in its output
    array, never the ``Enum`` member itself: on Python < 3.11,
    ``np.asarray(enum_member)`` for a ``str``-mixin ``Enum`` collapses to a
    single character taken from ``repr()`` (e.g. ``"ColumnClass.A_LIVE"`` ->
    ``"C"``), which silently breaks ``array == ColumnClass.X`` vectorized
    comparisons — verified to reproduce and miscount on this repo's
    Python 3.10 venv. Compare against ``ColumnClass.X.value`` (or the bare
    string) instead of the enum member.
    """

    A_LIVE = "A"       # varies on train AND test
    B_DEAD_TEST = "B"  # varies on train, constant on test
    C_OOV = "C"        # constant on train, varies on test
    D_DEAD_BOTH = "D"  # constant on both


def _col_variance_nonzero(X: np.ndarray | sparse.csr_matrix) -> np.ndarray:
    """Boolean mask: column has var > 0, i.e. it is not a constant column."""
    if sparse.issparse(X):
        X = X.tocsc()
        # For a column that is constant, min == max. Sparse matrices make
        # per-column min/max reads awkward, so compare nnz-derived mean vs
        # a fully-materialized min/max only when needed is unnecessary here:
        # min/max are both cheap because scipy computes them without densifying.
        col_min = np.asarray(X.min(axis=0).todense()).ravel()
        col_max = np.asarray(X.max(axis=0).todense()).ravel()
    else:
        X = np.asarray(X)
        col_min = X.min(axis=0)
        col_max = X.max(axis=0)
    return col_min != col_max


class ColumnTaxonomy:
    """Classifies columns of a view into A/B/C/D using train and test variance.

    Logs a warning on every call since it is the one legitimate place that
    reads ``X_te`` outside the Oracle-A selector.
    """

    def classify(
        self, X_tr: np.ndarray | sparse.csr_matrix, X_te: np.ndarray | sparse.csr_matrix
    ) -> np.ndarray:
        """Return an array of plain-string class labels ('A'/'B'/'C'/'D'), one per column.

        See the module-level note on :class:`ColumnClass` for why these are
        plain strings (``.value``) and not ``Enum`` members.
        """
        logger.warning(
            "ColumnTaxonomy.classify() reads X_test — diagnostic/oracle use only, "
            "never for selecting columns fed to an evaluated model."
        )
        if X_tr.shape[1] != X_te.shape[1]:
            raise ValueError(f"Column count mismatch: train={X_tr.shape[1]}, test={X_te.shape[1]}")

        tr_varies = _col_variance_nonzero(X_tr)
        te_varies = _col_variance_nonzero(X_te)

        classes = np.empty(X_tr.shape[1], dtype=object)
        classes[tr_varies & te_varies] = ColumnClass.A_LIVE.value
        classes[tr_varies & ~te_varies] = ColumnClass.B_DEAD_TEST.value
        classes[~tr_varies & te_varies] = ColumnClass.C_OOV.value
        classes[~tr_varies & ~te_varies] = ColumnClass.D_DEAD_BOTH.value
        return classes

    @staticmethod
    def summary(classes: np.ndarray, view_name: str) -> pd.DataFrame:
        """One-row-per-class count/percentage table for a single view."""
        n = len(classes)
        counts = pd.Series(classes).value_counts()
        rows = []
        for cls in ColumnClass:
            count = int(counts.get(cls.value, 0))
            rows.append(
                {
                    "view": view_name,
                    "class": cls.value,
                    "n_cols": count,
                    "pct": 100.0 * count / n if n else 0.0,
                }
            )
        rows.append({"view": view_name, "class": "total", "n_cols": n, "pct": 100.0})
        return pd.DataFrame(rows)
