#!/usr/bin/env python3
"""Run all three archived gallery versions."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VERSIONS = (
    ("Atlas", ROOT / "01-atlas" / "scripts" / "serve_gallery.py", 8051),
    ("Crop Lab", ROOT / "02-crop-lab" / "scripts" / "serve_gallery.py", 8052),
    ("Minimal", ROOT / "03-minimal" / "scripts" / "serve_gallery.py", 8053),
)


def main() -> None:
    processes = [
        subprocess.Popen([sys.executable, str(script), "--port", str(port)])
        for _, script, port in VERSIONS
    ]
    for name, _, port in VERSIONS:
        print(f"{name}: http://127.0.0.1:{port}", flush=True)
    try:
        for process in processes:
            process.wait()
    except KeyboardInterrupt:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()


if __name__ == "__main__":
    main()
