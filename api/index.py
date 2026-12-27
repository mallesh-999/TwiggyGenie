"""Vercel serverless entrypoint exposing the TwiggyGenie FastAPI app."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"

for path_entry in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from app.main import app  # noqa: E402, F401
