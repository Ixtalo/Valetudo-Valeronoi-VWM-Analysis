#!/usr/bin/env python3
"""Count measurement data points in Valetudo WiFi Map (.vwm) files."""

import argparse
import json
import sys


def count_measurements(file_path):
    """Return the number of measurement entries in a .vwm file."""
    with open(file_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    # "measurements" is a top-level array in the vwm document
    return len(data.get("measurements", []))


def main():
    parser = argparse.ArgumentParser(
        description="Count measurement data points in .vwm files."
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="One or more .vwm files to process.",
    )
    parser.add_argument(
        "-n",
        "--names-only",
        action="store_true",
        help="Only print the file names (no measurement counts).",
    )
    parser.add_argument(
        "--min",
        type=int,
        default=None,
        metavar="N",
        help="Only show files with at least N measurements.",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=None,
        metavar="N",
        help="Only show files with at most N measurements.",
    )
    args = parser.parse_args()

    for file_path in args.files:
        try:
            count = count_measurements(file_path)
        except (OSError, json.JSONDecodeError) as error:
            # Report errors on stderr but keep processing remaining files
            print(f"{file_path}: ERROR ({error})", file=sys.stderr)
            continue

        # Apply min/max filters (skip files outside the range)
        if args.min is not None and count < args.min:
            continue
        if args.max is not None and count > args.max:
            continue

        if args.names_only:
            print(file_path)
        else:
            print(f"{file_path}: {count}")


if __name__ == "__main__":
    main()
