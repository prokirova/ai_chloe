"""Entrypoint for the packaged interpreter, with no working-directory imports."""

import multiprocessing
import os
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from chloe.migration import load_environment

    home = Path(os.environ.get("CHLOE_HOME") or Path.home() / ".chloe").expanduser()
    load_environment(home / "desktop.env")
    from chloe.platform.desktop import main

    raise SystemExit(main())
