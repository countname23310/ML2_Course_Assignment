# -*- coding: utf-8
"""Thin wrapper -> server/pipeline_report.py"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parent / "server"
subprocess.run([sys.executable, str(SERVER / "pipeline_report.py"), *sys.argv[1:]], check=True)
