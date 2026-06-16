# -*- coding: utf-8 -*-
"""Step 1 only: teacher predict on unlabeled pool + export filtered pseudo labels.

  python run_export_pseudo_labels.py --unlabeled-dir /path/to/pngs \\
    --out-dir runs/pseudo_export --conf-threshold 0.70 --margin-threshold 0.12
"""
from __future__ import annotations

import run_blend_self_train as _blend


def main() -> None:
    import sys

    if "--export-pseudo-only" not in sys.argv:
        sys.argv.append("--export-pseudo-only")
    _blend.main()


if __name__ == "__main__":
    main()
