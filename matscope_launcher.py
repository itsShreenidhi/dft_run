"""Windows launcher that runs the bundled MatScope Streamlit app."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    if getattr(sys, "frozen", False):
        bundle_root = Path(sys._MEIPASS)
        app_path = bundle_root / "project" / "app.py"
        local_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "MatScope"
        os.environ.setdefault("MATSCOPE_STATE_DIR", str(local_data))
    else:
        app_path = Path(__file__).resolve().parent / "app.py"
        os.environ.setdefault("MATSCOPE_STATE_DIR", str(app_path.parent))

    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    os.chdir(app_path.parent)
    sys.argv = [
        "streamlit", "run", str(app_path),
        "--server.address", "127.0.0.1",
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
    ]
    from streamlit.web import cli as stcli
    stcli.main()


if __name__ == "__main__":
    main()
