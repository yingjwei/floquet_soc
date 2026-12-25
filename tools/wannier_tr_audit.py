# -*- coding: utf-8 -*-
"""Command-line wrapper for the Wannier TR audit (implementation lives in
``floquet_soc.validation.wannier_audit``).  Kept here so the familiar
``python tools/wannier_tr_audit.py`` entry point keeps working.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from floquet_soc.validation.wannier_audit import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
