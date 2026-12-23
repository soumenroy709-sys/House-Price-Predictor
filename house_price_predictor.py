"""Compatibility entry point for Streamlit Cloud.

The maintained Streamlit application is in app.py.
This file forwards older deployments configured to run
house_price_predictor.py to the maintained application.
"""
from pathlib import Path
import runpy

APP_FILE = Path(__file__).resolve().parent / "app.py"

if not APP_FILE.is_file():
    raise FileNotFoundError(
        f"Could not find {APP_FILE}. Ensure app.py is committed beside this file."
    )

runpy.run_path(str(APP_FILE), run_name="__main__")
