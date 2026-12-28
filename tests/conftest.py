"""Общая настройка тестов Chloe.

Каждый тест работает в одноразовой домашней папке, поэтому настоящие
~/.chloe и рабочий каталог не затрагиваются.

Модель в тестах подменяется на уровне chloe.llm (см. fake-клиенты в тестах),
так что настоящий разбор ответов chloe.llm.chat тоже проверяется.
"""

import os
import sys
import tempfile

_home = tempfile.TemporaryDirectory(prefix="chloe-tests-")
_tmp = _home.name
os.environ["CHLOE_HOME"] = os.path.join(_tmp, ".chloe")
os.environ["CHLOE_WORKDIR"] = os.path.join(_tmp, "workspace")
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import pytest  # noqa: E402


def pytest_unconfigure(config):
    memory = sys.modules.get("chloe.memory")
    if memory is not None:
        memory._db.close()
    _home.cleanup()


@pytest.fixture(autouse=True)
def _default_provider(monkeypatch):
    """По умолчанию тесты идут через провайдера ollama; test_toolcall.py выбирает llama сам."""
    import chloe.llm as llm
    import chloe.config as config

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm, "LLM_PROVIDER", "ollama")
