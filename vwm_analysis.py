#!/usr/bin/env python3
"""Entry point for the refactored, class-based vwm analysis package.

Usage:
    python vwm_analysis.py path/to/run1.vwm path/to/run2.vwm ...
    python vwm_analysis.py data/*.vwm -o /tmp/my_output
    python vwm_analysis.py data/*.vwm --threshold -65 --ap-position 650,620

The actual implementation lives in the ``vwm`` package for maintainability.
"""

from vwm.cli import app

if __name__ == "__main__":
    app()
