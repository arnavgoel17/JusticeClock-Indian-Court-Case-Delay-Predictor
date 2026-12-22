"""Shared Streamlit components for the JusticeClock app."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_PATH = str(Path(__file__).resolve().parents[2] / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)
