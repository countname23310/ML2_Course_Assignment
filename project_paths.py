# -*- coding: utf-8 -*-
"""Shared import paths for the Week 15 repo."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
REFERENCE = ROOT / "refrence"


def setup_paths(*, include_reference: bool = False) -> Path:
    for p in (ROOT, VENDOR):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    if include_reference and REFERENCE.is_dir():
        s = str(REFERENCE)
        if s not in sys.path:
            sys.path.insert(0, s)
    return ROOT
