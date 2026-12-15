"""Launch the Explorer on loopback from any working directory."""

import os
import sys
from pathlib import Path


def main() -> None:
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")
    from streamlit.web.cli import main as streamlit

    sys.argv = [
        "streamlit",
        "run",
        "app/xai_explorer.py",
        "--server.address=127.0.0.1",
        "--server.port=8774",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        *sys.argv[1:],
    ]
    streamlit()


if __name__ == "__main__":
    main()
