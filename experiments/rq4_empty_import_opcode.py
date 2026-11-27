"""T24 — opcode profile of the 48 empty-import test ransomware samples (Phase 16, R8).

Question (Section 5.5): the 48 held-out ransomware samples with empty import vectors are
either a static-extraction failure on packed/malformed binaries or a genuine packer
signature. The released opcode n-gram views give one indirect check that needs no
binary: if extraction failed wholesale, the same files should also have empty (or
near-empty) opcode vectors; if only the import table is empty while opcodes are
plentiful, the import emptiness is a property of the binary as released, not of the
extractor. This does not decide between the two hypotheses; it narrows them.

Design (fixed before running): for the 3/4/5-gram views read directly from the CSVs
(float64 counts; see t23 for why not ViewLoader), compare three held-out groups —
48 empty-import ransomware, 337 other ransomware, 133 benign — on (i) total opcode
count (row sum), (ii) number of nonzero n-grams out of 1,000, (iii) the share of
all-zero opcode rows, and (iv) the top-5 n-grams by mean within-sample share. Pure
re-read of released feature files; nothing is fitted. It touches held-out rows, so it
is registered as post-hoc ``t24_empty_import_opcode`` (descriptive, no model).

Outputs (results/p16/)
  t24_empty_import_opcode.csv        view, group, n, median_total, iqr_lo, iqr_hi, median_nonzero, frac_all_zero_rows
  t24_empty_import_opcode_top5.csv   view, group, rank, ngram, mean_share

Run
  .env/bin/python experiments/rq4_empty_import_opcode.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from effdim.experiment import ResultsWriter
from effdim.load import TEST_GW_ID_RANGE, TEST_RW_ID_RANGE, ViewLoader
from experiments.rq4_import_shortcut import empty_import_mask

logger = logging.getLogger(__name__)
VIEWS = ("3gram", "4gram", "5gram")
OUT = Path("results/p16")
META_COLS = ["ID", "filename", "RG", "family"]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    loader = ViewLoader()
    v, _, e_te = empty_import_mask(loader)                      # imported_dll view is 0/1: int8 cast is exact
    empty_ids = set(np.asarray(v.ids_te)[e_te & (v.y_te == 1)])
    assert len(empty_ids) == 48, len(empty_ids)
    rows, tops = [], []
    for view in VIEWS:
        df = pd.read_csv(f"dataset/CSVs/Individual/{view}.csv")
        ids = df["ID"].to_numpy(); rg = df["RG"].to_numpy()
        te = ((ids >= TEST_GW_ID_RANGE[0]) & (ids <= TEST_GW_ID_RANGE[1])) | ((ids >= TEST_RW_ID_RANGE[0]) & (ids <= TEST_RW_ID_RANGE[1]))
        cols = [c for c in df.columns if c not in META_COLS]
        X = df.loc[te, cols].to_numpy(dtype=np.float64); ids_te = ids[te]; rg_te = rg[te]
        groups = {"empty_import_ransomware": np.isin(ids_te, list(empty_ids)),
                  "other_ransomware": (rg_te == 1) & ~np.isin(ids_te, list(empty_ids)),
                  "benign": rg_te == 0}
        assert groups["empty_import_ransomware"].sum() == 48 and groups["other_ransomware"].sum() == 337 and groups["benign"].sum() == 133
        for g, m in groups.items():
            Xg = X[m]; tot = Xg.sum(1); nz = (Xg > 0).sum(1)
            rows.append({"view": view, "group": g, "n": int(m.sum()), "median_total": float(np.median(tot)),
                         "iqr_lo": float(np.percentile(tot, 25)), "iqr_hi": float(np.percentile(tot, 75)),
                         "median_nonzero": float(np.median(nz)), "min_nonzero": int(nz.min()),
                         "frac_all_zero_rows": float((tot == 0).mean())})
            share = Xg / np.clip(tot[:, None], 1, None)
            top = np.argsort(-share.mean(0))[:5]
            tops += [{"view": view, "group": g, "rank": r + 1, "ngram": cols[j], "mean_share": float(share.mean(0)[j])} for r, j in enumerate(top)]
    out = pd.DataFrame(rows); ResultsWriter.write_summary(out, OUT / "t24_empty_import_opcode.csv")
    top5 = pd.DataFrame(tops); ResultsWriter.write_summary(top5, OUT / "t24_empty_import_opcode_top5.csv")
    from effdim.posthoc import record
    record(name="t24_empty_import_opcode",
           purpose="Descriptive opcode-n-gram profile (total count, nonzero n-grams, all-zero share, top-5 shares) of the 48 "
                   "empty-import held-out ransomware samples against the other 337 held-out ransomware and the 133 benign files. "
                   "Pure re-read of released features; no model fitted.",
           config_used={"views": list(VIEWS), "groups": ["empty_import_ransomware", "other_ransomware", "benign"]},
           outputs=[str(OUT / "t24_empty_import_opcode.csv"), str(OUT / "t24_empty_import_opcode_top5.csv")], notes="Phase 16 R8.")
    pd.set_option("display.width", 220)
    print(out.round(1).to_string(index=False)); print(top5.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
