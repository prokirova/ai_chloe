"""Create a disposable project for Desktop acceptance on either platform."""

import argparse
import json
import subprocess
from pathlib import Path


def fixture(folder):
    project = folder / "Магазин"
    project.mkdir()
    (project / "README.md").write_text(
        "# Заказы\n\nСервис рассчитывает сумму заказа.\nСтоимость доставки хранится в модуле заказа.\n", "utf8"
    )
    source = project / "заказ.py"
    source.write_text("def total(price, delivery):\n    return price - delivery\n", "utf8")
    (project / "test_total.py").write_text(
        "import time\nfrom pathlib import Path\nfrom заказ import total\n\ndef test_total():\n"
        "    with Path('runs.txt').open('a') as runs:\n        runs.write('1')\n"
        "    time.sleep(2)\n    assert total(450, 50) == 500\n", "utf8"
    )
    (project / "доставка.diff").write_text(
        "--- a/заказ.py\n+++ b/заказ.py\n@@ -1,2 +1,2 @@\n def total(price, delivery):\n"
        "-    return price - delivery\n+    return price + delivery\n", "utf8"
    )
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    work = folder / "Файлы"
    work.mkdir()
    (work / "заказы.csv").write_text("Город,Заказы,Сумма\nПермь,6,3500\nТула,9,5200\n", "utf8")
    return project, work, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="An existing, temporary test directory")
    folder = parser.parse_args().folder.resolve(strict=True)
    home = folder / "home"
    home.mkdir(exist_ok=True)
    project, work, _ = fixture(folder)
    with (home / "desktop.json").open("x", encoding="utf-8") as settings:
        json.dump({"projects": [str(project)]}, settings, ensure_ascii=False)
    print(f"CHLOE_HOME={home}")
    print(f"CHLOE_WORKDIR={work}")
