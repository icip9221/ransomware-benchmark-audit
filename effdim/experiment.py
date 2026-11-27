"""Shared scaffolding for experiment scripts (Template Method pattern).

Subclasses implement :meth:`Experiment.run`; the base class supplies a
uniform CLI (``--views``, ``--dry-run``) and logging setup so each
``experiments/e*.py`` script stays focused on its own logic.
"""
from __future__ import annotations

import argparse
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_VIEWS = ["header", "imported_dll", "function_call", "entropy"]


class ResultsWriter:
    """Writes result tables without ever overwriting an existing file.

    ``write_summary`` is for one-shot tables: if the target already exists,
    a timestamp is inserted before the extension instead of overwriting.
    ``append_row`` is for growing per-fold logs: it appends one row,
    writing the header only when the file is first created.
    """

    @staticmethod
    def write_summary(df: pd.DataFrame, path: Path) -> Path:
        path = Path(path)
        if path.exists():
            ts = datetime.now().strftime("%Y%m%dT%H%M%S")
            path = path.with_name(f"{path.stem}_{ts}{path.suffix}")
            logger.warning("Target exists; writing to %s instead", path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info("Wrote %d rows to %s", len(df), path)
        return path

    @staticmethod
    def append_row(row: dict, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=write_header)


class Experiment(ABC):
    """Template Method base class: uniform CLI, subclass supplies ``run``."""

    name: str = "experiment"

    def build_arg_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=self.name)
        parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Run a small subset (e.g. 2 folds/families) for a quick end-to-end check",
        )
        return parser

    @abstractmethod
    def run(self, args: argparse.Namespace) -> None:
        ...

    def main(self, argv: list[str] | None = None) -> None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        args = self.build_arg_parser().parse_args(argv)
        self.run(args)
