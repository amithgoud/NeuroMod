"""Command-line entry points for experiments and AAT artifacts."""
import argparse
import logging
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("experiment")
    runner.add_argument("--config", type=Path, required=True)
    runner.add_argument("--resume", action="store_true")
    for name in ("analyze", "report"):
        command = commands.add_parser(name)
        command.add_argument("--profile", choices=("smoke", "pilot", "full"), required=True)
        if name == "analyze":
            command.add_argument("--bootstrap", type=int, default=1000)
    for command in (runner, *[commands.choices[name] for name in ("analyze", "report")]):
        command.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "experiment":
            from .config import load_config
            from .experiment import experiment

            cfg = load_config(args.config)
            label = "reduced" if cfg.get("design_label") == "reduced" else cfg["profile"]
            rows = experiment(cfg, args.output_dir or Path("artifacts") / label, args.resume)
            failures = sum(row["run"]["status"] == "failed" for row in rows)
            logging.info("%d attempted, %d failed", len(rows), failures)
            return int(bool(failures))
        root = args.output_dir or Path("artifacts") / args.profile
        if args.command == "analyze":
            from .statistics import analyze

            analyze(root, args.profile, args.bootstrap)
        else:
            from .reporting import report

            report(root, args.profile)
    except (OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
