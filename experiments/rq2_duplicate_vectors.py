"""T29 — duplicate feature vectors: integrity table and grouped re-runs (Phase 17, review M2).

Why
---
The manuscript says a prior audit "identified duplicate feature vectors" and stops
there. PROJECT_AUDIT.md F-13 had the numbers (e.g. 17 DLL signatures shared across
the train/test split, ~47% of LOFO held-out DLL rows with a signature already seen in
training), and paper v3 reported that only 33.6% of DLL vectors are unique. The peer
review (Major Comment 2) asks for (a) a quantitative integrity table and (b) the key
analyses re-run with duplicate clusters kept inside one fold, preferably also grouping
versions of the same benign application.

Pre-registered design (fixed before the first run)
--------------------------------------------------
Stage ``table`` (reads train AND test feature rows and labels; descriptive, nothing
fitted). Per view (header, entropy, imported_dll, function_call): a row signature is
the exact byte content of its feature vector. Reported: rows, unique signatures,
rows in clusters of size >= 2, largest cluster, all-zero rows; clusters / rows that
span train and test; span two or more ransomware families; span both labels; span the
two benign batches; and, for LOFO, the share of training ransomware rows whose
signature also occurs in ANOTHER training family.

Stage ``holdout`` (re-read of results/m3_predictions.csv, nothing fitted). For the 20
unfiltered configurations: recall on test ransomware rows whose view signature does /
does not occur anywhere in the training partition, and FPR on test benign rows likewise
(seed medians). Answers "is holdout performance carried by rows the model has
literally seen?".

Stage ``batch`` (fits on benign train AND benign test rows -> post-hoc registry entry
``t29_grouped_batch``). The benign-only batch test of Table 4 with the identical
estimators (``effdim.audit.batch_estimator``: RF 300 balanced / MaxAbs + L2 LR), five
folds, seed 0, under four fold schemes:
  row        StratifiedKFold — the original design (must reproduce T5 to 3 decimals);
  dup        StratifiedGroupKFold, groups = exact-duplicate clusters of the view;
  dup_prod   groups = union of duplicate clusters and benign PRODUCT lineage, a key
             derived from the file name (lower-cased, extension, "portable", "setup",
             "installer", architecture and version tokens removed; see ``product_key``);
  dedup      one row per signature (first occurrence), StratifiedKFold.
Null: 200 row-level label permutations (``default_rng(0)`` as T5) under the SAME fold
scheme, for every grouped/dedup cell; p = (1 + #{null >= obs}) / 201.
Prediction written down before running: grouping lowers the AUROC by at most a few
hundredths in header/entropy and somewhat more in DLL/API, where duplicate clusters are
large; every cell stays far above its null.

Outputs (results/p17/)
  t29_integrity.csv, t29_holdout_seen.csv, t29_grouped_batch.csv, t29_product_keys.csv

Run
  .env/bin/python experiments/rq2_duplicate_vectors.py --stage all --n-perm 200 --n-jobs 10
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from effdim.audit import batch_estimator
from effdim.experiment import ResultsWriter
from effdim.load import ViewLoader
from effdim.posthoc import record

logger = logging.getLogger(__name__)

VIEWS = ["header", "entropy", "imported_dll", "function_call"]
OUT_DIR = Path("results/p17")
_DROP = re.compile(r"(portable|setup|installer|install|english|online|win32|win64|x64|x86|"
                   r"64bit|32bit|64-bit|32-bit|amd64|_rev|build|update|full|free|lite)")


def product_key(filename: str) -> str:
    """Heuristic application lineage from a benign file name.

    'DOSBoxPortable_0.74.3.paf.exe' and 'DOSBox0.74-win32-installer.exe' -> 'dosbox';
    'CairoSetup_64bit.exe' -> 'cairo'. Windows system binaries keep their own name.
    """
    s = filename.lower()
    s = re.sub(r"(\.paf)?\.(exe|msi|com|scr)$", "", s)
    s = _DROP.sub(" ", s)
    m = re.search(r"[a-z]{2,}", s)
    if not m:
        return filename.lower()
    s = s[m.start():]
    s = re.split(r"[\s_\-.]*v?\d", s, maxsplit=1)[0]       # cut at the first version-like digit
    s = re.sub(r"[^a-z]", "", s)
    return s if len(s) >= 3 else filename.lower()


def signatures(X) -> np.ndarray:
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


def is_zero_row(X) -> np.ndarray:
    if sparse.issparse(X):
        return np.diff(sparse.csr_matrix(X).indptr) == 0
    return ~np.asarray(X).any(axis=1)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def group_ids(*keys: np.ndarray) -> np.ndarray:
    """Connected components of rows sharing ANY of the given keys."""
    n = len(keys[0])
    uf = UnionFind(n)
    for key in keys:
        first = {}
        for i, k in enumerate(key):
            if k in first:
                uf.union(i, first[k])
            else:
                first[k] = i
    return np.asarray([uf.find(i) for i in range(n)])


# ----------------------------------------------------------------------------- stage table
def stage_table(loader, names) -> pd.DataFrame:
    rows = []
    for v in VIEWS:
        d = loader.load(v)
        sig = np.r_[signatures(d.X_tr), signatures(d.X_te)]
        split = np.r_[np.zeros(len(d.y_tr)), np.ones(len(d.y_te))].astype(int)
        y = np.r_[d.y_tr, d.y_te].astype(int)
        fam = np.r_[d.fam_tr, d.fam_te]
        zero = np.r_[is_zero_row(d.X_tr), is_zero_row(d.X_te)]
        df = pd.DataFrame({"sig": sig, "split": split, "y": y, "fam": fam})
        g = df.groupby("sig")
        size = g.size()
        multi = size[size >= 2].index
        span_split = g.split.nunique() > 1
        span_label = g.y.nunique() > 1
        rw_fams = df[df.y == 1].groupby("sig").fam.nunique()
        bn_batches = df[df.y == 0].groupby("sig").split.nunique()
        tr_rw = df[(df.split == 0) & (df.y == 1)]
        fams_per_sig = tr_rw.groupby("sig").fam.nunique()
        other_fam = tr_rw.sig.map(fams_per_sig) > 1
        te_rows = df[df.split == 1]
        tr_sigs = set(df[df.split == 0].sig)
        rows.append({
            "view": v, "rows": len(df), "unique_signatures": int(len(size)),
            "pct_unique_rows": 100.0 * len(size) / len(df),
            "rows_in_dup_clusters": int(size[size >= 2].sum()), "dup_clusters": int(len(multi)),
            "largest_cluster": int(size.max()), "all_zero_rows": int(zero.sum()),
            "clusters_span_train_test": int(span_split[span_split].size),
            "test_rows_seen_in_train": int(te_rows.sig.isin(tr_sigs).sum()),
            "test_rw_rows_seen_in_train": int(te_rows[te_rows.y == 1].sig.isin(tr_sigs).sum()),
            "test_bn_rows_seen_in_train": int(te_rows[te_rows.y == 0].sig.isin(tr_sigs).sum()),
            "clusters_span_rw_families": int((rw_fams > 1).sum()),
            "clusters_span_labels": int(span_label.sum()),
            "rows_in_mixed_label_clusters": int(df.sig.map(span_label).sum()),
            "clusters_span_benign_batches": int((bn_batches > 1).sum()),
            "pct_train_rw_sig_in_other_train_family": 100.0 * float(other_fam.mean()),
        })
        logger.info("table %s: %s", v, {k: rows[-1][k] for k in ("unique_signatures", "rows_in_dup_clusters",
                                                                 "test_rows_seen_in_train", "clusters_span_labels")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage holdout
def stage_holdout(loader, preds_path: Path) -> pd.DataFrame:
    pred = pd.read_csv(preds_path)
    pred = pred[pred["filter"] == "none"]
    rows = []
    for v in VIEWS:
        d = loader.load(v)
        tr_sigs = set(signatures(d.X_tr))
        seen = pd.Series([s in tr_sigs for s in signatures(d.X_te)], index=d.ids_te)
        for m, g in pred[pred.view == v].groupby("model"):
            per_seed = []
            for _, gs in g.groupby("seed"):
                s = gs.id.map(seen).to_numpy(bool)
                yt, yp = gs.y_true.to_numpy(), gs.y_pred.to_numpy()
                rec = lambda mask: float(yp[mask & (yt == 1)].mean()) if (mask & (yt == 1)).any() else np.nan
                fpr = lambda mask: float(yp[mask & (yt == 0)].mean()) if (mask & (yt == 0)).any() else np.nan
                per_seed.append({"recall_seen": rec(s), "recall_unseen": rec(~s), "fpr_seen": fpr(s),
                                 "fpr_unseen": fpr(~s), "n_rw_seen": int((s & (yt == 1)).sum()),
                                 "n_bn_seen": int((s & (yt == 0)).sum())})
            r = pd.DataFrame(per_seed).median()
            rows.append({"view": v, "model": m, **r.to_dict()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage batch
def _cv_auroc(name, X, y, groups, seed=0):
    cv = (StratifiedKFold(5, shuffle=True, random_state=seed) if groups is None
          else StratifiedGroupKFold(5, shuffle=True, random_state=seed))
    p = cross_val_predict(batch_estimator(name, seed), X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def stage_batch(loader, names, n_perm, n_jobs) -> tuple[pd.DataFrame, pd.DataFrame]:
    t5 = pd.read_csv("results/p7/t5_batch_null.csv").set_index(["view", "classifier"])
    rows, keys = [], None
    for v in VIEWS:
        d = loader.load(v)
        gw, gwt = d.y_tr == 0, d.y_te == 0
        if sparse.issparse(d.X_tr):
            X = sparse.vstack([sparse.csr_matrix(d.X_tr[gw]), sparse.csr_matrix(d.X_te[gwt])]).astype(np.float64).tocsr()
        else:
            X = np.vstack([d.X_tr[gw], d.X_te[gwt]]).astype(np.float64)
        y = np.r_[np.zeros(int(gw.sum())), np.ones(int(gwt.sum()))].astype(int)
        ids = np.r_[d.ids_tr[gw], d.ids_te[gwt]]
        fn = names.loc[ids].to_numpy()
        prod = np.asarray([product_key(f) for f in fn])
        sig = signatures(X)
        if keys is None:
            keys = pd.DataFrame({"id": ids, "filename": fn, "product": prod, "batch": y})
        schemes = {
            "row": (np.arange(len(y)), None),
            "dup": (np.arange(len(y)), group_ids(sig)),
            "dup_prod": (np.arange(len(y)), group_ids(sig, prod)),
            "dedup": (np.unique(sig, return_index=True)[1], None),
        }
        for sname, (keep, groups) in schemes.items():
            Xs, ys = X[np.sort(keep)], y[np.sort(keep)]
            n_groups = len(np.unique(groups)) if groups is not None else len(ys)
            span = (pd.DataFrame({"g": groups, "y": y}).groupby("g").y.nunique() > 1).sum() if groups is not None else 0
            for name in ("rf", "logreg"):
                obs = _cv_auroc(name, Xs, ys, groups)
                row = {"view": v, "scheme": sname, "classifier": name, "n_rows": len(ys), "n_groups": int(n_groups),
                       "groups_span_both_batches": int(span), "n_batch1": int(ys.sum()), "observed_auroc": obs}
                if sname == "row":
                    ref = float(t5.loc[(v, name), "observed_auroc"])
                    if abs(obs - ref) > 1e-3:
                        raise SystemExit(f"{v}/{name}: row scheme {obs:.4f} does not reproduce T5 {ref:.4f}")
                elif n_perm > 0:
                    rng = np.random.default_rng(0)
                    perms = [rng.permutation(ys) for _ in range(n_perm)]
                    nulls = np.asarray(Parallel(n_jobs=n_jobs)(
                        delayed(_cv_auroc)(name, Xs, pm, groups) for pm in perms))
                    row.update({"n_perm": n_perm, "null_mean": float(nulls.mean()), "null_max": float(nulls.max()),
                                "p_perm": (1 + int((nulls >= obs).sum())) / (1 + n_perm)})
                rows.append(row)
                logger.info("batch %-13s %-8s %-6s n=%d groups=%d AUROC %.4f%s", v, sname, name, len(ys), n_groups,
                            obs, f" p={row['p_perm']:.4f}" if "p_perm" in row else "")
    return pd.DataFrame(rows), keys


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["table", "holdout", "batch", "all"], default="all")
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = p.parse_args(argv)
    logging.getLogger("effdim.taxonomy").setLevel(logging.ERROR)
    loader = ViewLoader()
    names = pd.read_csv("dataset/CSVs/Individual/header.csv", usecols=["ID", "filename"]).set_index("ID").filename

    if a.stage in ("table", "all"):
        t = stage_table(loader, names)
        ResultsWriter.write_summary(t, a.out_dir / "t29_integrity.csv")
        print(t.round(2).T.to_string())
    if a.stage in ("holdout", "all"):
        h = stage_holdout(loader, Path("results/m3_predictions.csv"))
        ResultsWriter.write_summary(h, a.out_dir / "t29_holdout_seen.csv")
        print(h.round(3).to_string(index=False))
    if a.stage in ("batch", "all"):
        b, keys = stage_batch(loader, names, a.n_perm, a.n_jobs)
        out_b = ResultsWriter.write_summary(b, a.out_dir / "t29_grouped_batch.csv")
        ResultsWriter.write_summary(keys, a.out_dir / "t29_product_keys.csv")
        record(name="t29_grouped_batch",
               purpose="Peer review M2: benign-only batch test (Table 4 estimators) re-run with exact-duplicate clusters "
                       "and benign product lineage kept inside one fold, and on de-duplicated rows.",
               config_used={"views": VIEWS, "classifiers": ["rf", "logreg"], "folds": 5, "seed": 0,
                            "schemes": ["row", "dup", "dup_prod", "dedup"], "n_perm": a.n_perm},
               outputs=[str(out_b)], notes="Benign rows only; no detector, no family label. Not used for model selection.")
        print(b.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
