"""Registry for Phase 6 post-hoc analyses that touch the test set.

The primary M3 evaluation (``experiments/pipeline_holdout_m3.py``) ran exactly once
and its outputs are frozen. Any later analysis that evaluates on the test
set must (a) use the locked configuration in ``configs/locked.yaml``,
(b) never feed back into model selection, and (c) register itself here so
the paper can state precisely what was computed on test and when.

Every entry records ``"used_for_model_selection": false`` — that is the
contract, not a hopeful label: nothing downstream of these files changes
``configs/locked.yaml``, and Phase 6 forbids re-tuning.
"""
from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
POSTHOC_DIR = REPO_ROOT / "results" / "m3_posthoc"
MANIFEST_PATH = POSTHOC_DIR / "manifest.json"
PRIMARY_M3_COMMIT = "b024d2b"


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not resolve git commit: %s", exc)
        return "unknown"


def load_locked(path: Path | None = None) -> dict:
    import yaml

    path = path or (REPO_ROOT / "configs" / "locked.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def record(
    name: str,
    purpose: str,
    config_used: dict[str, Any],
    outputs: list[str],
    notes: str = "",
    manifest_path: Path | None = None,
) -> None:
    """Append one entry to results/m3_posthoc/manifest.json — never replace.

    ``manifest_path`` (Phase 16, ``effdim.audit.test_access_log``) redirects the
    entry to another dataset's manifest with the same schema; the default is
    unchanged and remains the Moreira registry.

    Every call adds a new entry carrying ``run_index`` = 1 + number of
    earlier entries with the same ``name``. Re-running an analysis therefore
    leaves the earlier entry in place, so the manifest is a complete record
    of how many times each analysis touched the test set (audit finding B6:
    the Phase 6 version replaced entries by name, which could not prove
    "ran once"). Entries written before this fix were migrated with
    ``run_index: 1`` by :func:`migrate_manifest_v1`.

    ``config_used`` must be the subset of configs/locked.yaml actually used,
    so a reader can verify no parameter drifted from the locked values.
    """
    manifest_path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any]
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
    elif manifest_path != MANIFEST_PATH:
        manifest = {"note": "Test-access registry created by effdim.audit.test_access_log; every entry is an "
                            "analysis that touched the held-out split of this dataset.", "analyses": []}
    else:
        manifest = {
            "primary_m3": {
                "ran_once": True,
                "commit": PRIMARY_M3_COMMIT,
                "results": "results/m3_results.csv",
                "manifest": "results/m3_manifest.json",
                "note": (
                    "The primary M3 evaluation ran exactly once. Entries below are post-hoc "
                    "analyses that re-evaluate on the test set with the already-locked "
                    "configuration; none of them informed model or parameter selection."
                ),
            },
            "analyses": [],
        }

    prior = [a for a in manifest.get("analyses", []) if a.get("name") == name]
    entry = {
        "name": name,
        "run_index": len(prior) + 1,
        "purpose": purpose,
        "config_used": config_used,
        "outputs": outputs,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "used_for_model_selection": False,
    }
    if notes:
        entry["notes"] = notes
    if prior:
        logger.warning(
            "post-hoc analysis '%s' has already been recorded %d time(s); appending run_index=%d",
            name, len(prior), entry["run_index"],
        )

    manifest.setdefault("analyses", []).append(entry)
    manifest["manifest_version"] = 2

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("recorded post-hoc analysis '%s' in %s", name, manifest_path)


def migrate_manifest_v1(path: Path | None = None) -> int:
    """Stamp ``run_index: 1`` on every pre-B6 entry and mark the manifest as version 2.

    Idempotent: entries that already carry ``run_index`` are left untouched.
    Returns the number of entries updated. Entries are never removed or
    reordered, so the Phase 6 record is preserved verbatim.
    """
    path = path or MANIFEST_PATH
    with open(path) as f:
        manifest = json.load(f)
    n = 0
    for a in manifest.get("analyses", []):
        if "run_index" not in a:
            a["run_index"] = 1
            a["migration_note"] = (
                "Recorded under the Phase 6 replace-by-name manifest; run_index=1 assigned "
                "retroactively (audit B6). Absence of timestamped duplicate output files in "
                "results/m3_posthoc/ is the only evidence this analysis ran once."
            )
            n += 1
    manifest["manifest_version"] = 2
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("migrated %d manifest entries to run_index=1", n)
    return n


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(migrate_manifest_v1())
