"""Vercel Python serverless entrypoint exposing the FastAPI app."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api.main import app  # noqa: E402, F401
