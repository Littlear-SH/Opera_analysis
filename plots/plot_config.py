#!/usr/bin/env python3
"""
Shared experiment configuration loader for all plot_*.py scripts.

Instead of hard-coding experiment paths, colours and excluded wells in each
plotting script, they are declared once in ``plot_config.json``.  To run the
same analyses on a new dataset, copy that file, edit the roots and cohort
entries, and point the scripts at it:

    python plot_tumor_killing_tils.py --plot-config my_experiment.json

Typical use inside a plotting script
------------------------------------
    from plot_config import load_cohort, get_outdir, get_timepoints

    EXPERIMENTS = load_cohort("tpk")        # list of dicts
    OUTDIR      = get_outdir("tpk")         # Path, already created
    TP          = get_timepoints("tpk")     # dict: valid_hours / max_hours / ref_hour

Each experiment dict contains at least::

    id, label, path (Path), color, marker, exclude (set[str]), groups (dict)

plus whatever extra keys the JSON declares (``heatmap_well``, ``conditions``…).
``path`` is the analysis-output directory, i.e. ``<root>/<dir>/<analysis_subdir>``.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).parent / "plot_config.json"

_config_path: Path = DEFAULT_CONFIG
_cache: dict | None = None


# ── config file selection ─────────────────────────────────────────────────────

def set_config_path(path: str | Path | None) -> None:
    """Point the loader at a different JSON config (clears the cache)."""
    global _config_path, _cache
    if path is not None:
        _config_path = Path(path).expanduser().resolve()
        _cache = None


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    """Register the standard ``--plot-config`` flag on an ArgumentParser."""
    parser.add_argument(
        "--plot-config", type=Path, default=None,
        help="Experiment definitions JSON (default: plot_config.json next to the scripts)",
    )


def load_config() -> dict:
    """Parse and cache the JSON config."""
    global _cache
    if _cache is None:
        if not _config_path.exists():
            raise FileNotFoundError(
                f"Plot config not found: {_config_path}\n"
                f"Copy plot_config.json and pass it with --plot-config."
            )
        with open(_config_path) as fh:
            _cache = json.load(fh)
    return _cache


# ── resolution helpers ────────────────────────────────────────────────────────

def _resolve_root(name: str) -> Path:
    """Resolve a named root to an absolute path, relative to the config file."""
    cfg = load_config()
    roots = cfg.get("roots", {})
    if name not in roots:
        raise KeyError(f"Unknown root {name!r}; config defines {sorted(roots)}")
    return (_config_path.parent / roots[name]).resolve()


def load_cohort(cohort: str) -> list[dict]:
    """
    Return the experiment list for a cohort (e.g. "tpk", "cell_line").

    Paths are resolved to absolute ``Path`` objects and ``exclude`` is
    converted to a ``set`` so scripts can use it directly.
    """
    cfg = load_config()
    cohorts = cfg.get("cohorts", {})
    if cohort not in cohorts:
        raise KeyError(f"Unknown cohort {cohort!r}; config defines {sorted(cohorts)}")

    experiments = []
    for raw in cohorts[cohort]:
        exp = deepcopy(raw)
        root = _resolve_root(exp.pop("root"))
        subdir = exp.pop("analysis_subdir", "analysis_output")
        exp["exp_dir"] = root / exp["dir"]
        exp["path"] = exp["exp_dir"] / subdir
        exp["exclude"] = set(exp.get("exclude", []))
        exp.setdefault("label", exp["id"])
        exp.setdefault("groups", {})
        experiments.append(exp)
    return experiments


def get_outdir(cohort: str, create: bool = True) -> Path:
    """Figure output directory for a cohort, created on demand."""
    cfg = load_config()
    rel = cfg.get("output_dirs", {}).get(cohort)
    if rel is None:
        raise KeyError(f"No output_dir configured for cohort {cohort!r}")
    outdir = (_config_path.parent / rel).resolve()
    if create:
        outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def get_timepoints(cohort: str) -> dict:
    """Timepoint grid settings (valid_hours / max_hours / ref_hour / tolerance)."""
    cfg = load_config()
    tp = cfg.get("timepoints", {}).get(cohort)
    if tp is None:
        raise KeyError(f"No timepoints configured for cohort {cohort!r}")
    return deepcopy(tp)


def group_of(exp: dict, key: str) -> str | None:
    """Look up a row_group name for an experiment, e.g. group_of(exp, "til")."""
    return exp.get("groups", {}).get(key)


# ── self-check ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate the plot configuration")
    add_config_arg(ap)
    args = ap.parse_args()
    set_config_path(args.plot_config)

    cfg = load_config()
    print(f"Config: {_config_path}\n")
    for cohort in cfg.get("cohorts", {}):
        print(f"[{cohort}]")
        for exp in load_cohort(cohort):
            ok = "OK " if exp["path"].is_dir() else "MISSING"
            print(f"  {ok}  {exp['id']:<12} {exp['path']}")
            if exp["exclude"]:
                print(f"            excluded wells: {sorted(exp['exclude'])}")
        try:
            print(f"  outdir: {get_outdir(cohort, create=False)}")
        except KeyError:
            pass
        print()
