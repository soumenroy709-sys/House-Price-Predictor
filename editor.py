"""Compatibility entry point for Streamlit deployments configured to run editor.py.

The maintained Streamlit application lives in app.py. Keep this file as a
small launcher so older Streamlit Cloud configurations continue to work.
"""
from pathlib import Path
import runpy

APP_FILE = Path(__file__).resolve().parent / "app.py"

if not APP_FILE.is_file():
    raise FileNotFoundError(
        f"Could not find {APP_FILE}. Ensure app.py is committed beside editor.py."
    )

runpy.run_path(str(APP_FILE), run_name="__main__")
