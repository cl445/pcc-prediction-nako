"""Command-line handling shared by the analysis scripts."""

from __future__ import annotations

import argparse


def parse_no_arguments(doc: str | None) -> None:
    """Parse the command line of a script that takes no arguments.

    A script without an argument parser ignores whatever it is given, so
    ``--help`` or a mistyped option starts the full run. Calling this first
    makes ``--help`` print the module docstring and exit, and makes any other
    argument an error, before the script has read or written anything.
    """
    parser = argparse.ArgumentParser(
        description=doc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args()
