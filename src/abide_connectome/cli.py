"""Command line: ``abide-connectome {prepare,run,report,info}``.

Equivalent: ``python -m abide_connectome ...``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from abide_connectome import __version__
from abide_connectome.config import STAGES, load_config
from abide_connectome.utils import environment_info, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abide-connectome",
        description="Leakage-aware benchmark of resting-state fMRI connectome classifiers "
                    "for autism on ABIDE I.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="download and cache the data (needs internet)")
    prepare.add_argument("--config", type=Path, required=True)

    readme_help = "write the headline results into README.md between the RESULTS markers"
    run = sub.add_parser("run", help="run the analysis (all stages by default)")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--stages", nargs="+", choices=STAGES, default=None,
                     help="run only these stages (outputs of earlier stages are reused)")
    run.add_argument("--n-jobs", type=int, default=None,
                     help="worker processes (default: from config; -1 = all allocated CPUs)")
    run.add_argument("--update-readme", type=Path, nargs="?", const=Path("README.md"),
                     default=None, help=readme_help)

    report = sub.add_parser("report", help="rebuild figures and tables from saved results")
    report.add_argument("--config", type=Path, required=True)
    report.add_argument("--update-readme", type=Path, nargs="?", const=Path("README.md"),
                        default=None, help=readme_help)

    sub.add_parser("info", help="print the versions of Python and the scientific stack")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "info":
        print(json.dumps(environment_info(), indent=2))
        return 0
    cfg = load_config(args.config)
    if args.command == "prepare":
        setup_logging()
        if cfg.data.source != "abide":
            print("This config uses synthetic data: nothing to download.")
            return 0
        from abide_connectome.data import prepare_abide

        print(f"Data cached in {prepare_abide(cfg.data)}")
        return 0

    from abide_connectome.pipeline import run_pipeline

    stages = ["report"] if args.command == "report" else args.stages
    run_pipeline(cfg, stages=stages, n_jobs=getattr(args, "n_jobs", None),
                 readme=args.update_readme)
    return 0
