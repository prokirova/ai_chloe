"""Package only the local server and its adapter. Never collect the repository or .env."""

from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "desktop"
EXCLUDED = (
    "torch", "tensorflow", "numpy", "scipy", "pandas", "sklearn", "matplotlib", "IPython", "pytest",
    "playwright", "selenium", "pyautogui", "pywinauto", "winrt", "telegram", "mcp", "ddgs",
    "tkinter", "pylsp", "jedi", "faster_whisper", "av", "cv2", "onnxruntime",
)


if __name__ == "__main__":
    PyInstaller.__main__.run([
        "--name", "chloe-runtime", "--noconfirm", "--onedir", "--noupx", "--console",
        "--distpath", str(BUILD / "dist"), "--specpath", str(BUILD / "spec"),
        "--workpath", str(BUILD / "work"), "--paths", str(ROOT),
        "--add-data", f"{ROOT / 'VERSION'}:.",
        "--collect-data", "jsonschema_specifications",
        "--hidden-import", "tree_sitter_python",
        "--hidden-import", "tree_sitter_javascript",
        "--hidden-import", "tree_sitter_typescript",
        *(arg for module in EXCLUDED for arg in ("--exclude-module", module)),
        str(Path(__file__).with_name("runtime.py")),
    ])
