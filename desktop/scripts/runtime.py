"""Entrypoint for the packaged interpreter, with no working-directory imports."""

import multiprocessing
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from chloe.migration import LEGACY_WORK, load_environment

    home = Path(os.environ.get("CHLOE_HOME") or Path.home() / ".chloe").expanduser()
    load_environment(home / "desktop.env")
    if sys.platform == "darwin" and not os.getenv("CHLOE_WORKDIR"):
        # A Finder launch has no shell environment. Reuse an existing workspace
        # in Documents if there is no configured or previously used default.
        user = Path.home()
        documents = user / "Documents" / "ChloeWorkspace"
        if not any((user / name).exists() for name in ("ChloeWorkspace", LEGACY_WORK)) and documents.is_dir():
            os.environ["CHLOE_WORKDIR"] = str(documents)
    from chloe.platform.desktop import main

    raise SystemExit(main())
