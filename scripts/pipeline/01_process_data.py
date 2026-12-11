"""Process raw NAKO CSV files into Parquet format.

Reads raw CSV files from the NAKO data directory (configured in config.toml)
and writes cleaned Parquet files to data/processed/, replacing the files
that are there.

Usage:
    uv run python scripts/pipeline/01_process_data.py
    uv run python scripts/pipeline/01_process_data.py --list
    uv run python scripts/pipeline/01_process_data.py --only mri1,mental_health
"""

import argparse
import logging
import sys

from rich.console import Console
from rich.logging import RichHandler

from pcc_analysis.config import get_processed_dir
from pcc_analysis.data_processing.orchestrator import PROCESSOR_NAMES, process_all

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--only",
        metavar="NAMES",
        help="comma-separated processors to run instead of all (see --list)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the processor names and the output directory, then exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        print(f"Output directory: {get_processed_dir()}")
        print("\n".join(PROCESSOR_NAMES))
        return
    only = None
    if args.only is not None:
        only = [name.strip() for name in args.only.split(",") if name.strip()]
        unknown = sorted(set(only) - set(PROCESSOR_NAMES))
        if unknown:
            sys.exit(f"Unknown processor(s): {', '.join(unknown)}. See --list.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )

    console.rule("[bold]NAKO Data Processing")
    console.print(f"Writing to {get_processed_dir()}")

    try:
        outputs = process_all(only=only)
    except (FileNotFoundError, RuntimeError) as e:
        console.print(f"[red]{e}")
        sys.exit(1)

    console.rule("[bold green]Processing Complete")
    for name, path in outputs.items():
        console.print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
