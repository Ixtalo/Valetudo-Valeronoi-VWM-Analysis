# vwm/loader.py
"""Loading of .vwm documents and timestamp extraction."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, field_validator


class VwmMeasurement(BaseModel):
    """Single WiFi measurement entry."""

    x: float
    y: float
    wifi: int = 0
    data: list[float] = []


class VwmDocument(BaseModel):
    """Validated top-level VWM document structure."""

    version: int = 1
    measurements: list[VwmMeasurement] = []
    map: dict[str, Any]

    @field_validator("map")
    @classmethod
    def validate_map(cls, v: dict) -> dict:
        if "layers" not in v:
            logger.warning("VWM document map has no 'layers' field – analysis may fail")
        return v


class VwmLoader:
    """Load .vwm JSON documents, tolerating several wrapper formats."""

    # Matches: wifi_2026-06-13_0130.vwm  →  groups: ("2026-06-13", "0130")
    _TS_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})[_T](\d{2}:?\d{2})")

    @classmethod
    def load(cls, filepath: str) -> dict:
        """Load, unwrap and validate a .vwm file. Returns a plain dict."""
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        doc = VwmDocument.model_validate(cls._unwrap(raw))
        return doc.model_dump()

    @staticmethod
    def _unwrap(data: dict) -> dict:
        """Normalize various document wrapper formats to a flat structure."""
        if "vwmDocument" in data:
            return data["vwmDocument"]
        if "map" in data and "measurements" in data:
            return data
        first = next(iter(data), None)
        if first and isinstance(data[first], dict) and "map" in data[first]:
            return data[first]
        return data

    @classmethod
    def extract_timestamp(cls, filepath: str) -> str:
        """Derive a sortable timestamp label from the filename.

        Priority:
          1. Date pattern in filename:  wifi_2026-06-13_0130.vwm  →  "2026-06-13_0130"
          2. File mtime fallback:       →  "2026-06-13_0130"
        """
        stem = Path(filepath).stem
        m = cls._TS_PATTERN.search(stem)
        if m:
            return f"{m.group(1)}_{m.group(2).replace(':', '')}"

        logger.debug(f"No date pattern in '{stem}', falling back to mtime")
        try:
            ts = datetime.fromtimestamp(os.path.getmtime(filepath))
            return ts.strftime("%Y-%m-%d_%H%M")
        except OSError:
            return stem
