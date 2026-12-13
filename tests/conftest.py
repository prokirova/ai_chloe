"""Общая настройка тестов Chloe.

Каждый тест работает в одноразовой домашней папке, поэтому настоящие
~/.dave и рабочий каталог не затрагиваются.

Модель в тестах подменяется на уровне dave.llm (см. fake-клиенты в тестах),
так что настоящий разбор ответов dave.llm.chat тоже проверяется.
"""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="dave-tests-")
os.environ["DAVE_HOME"] = os.path.join(_tmp, ".dave")
os.environ["DAVE_WORKDIR"] = os.path.join(_tmp, "workspace")

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _default_provider(monkeypatch):
    """По умолчанию тесты идут через провайдера ollama; test_toolcall.py выбирает llama сам."""
    import dave.llm as llm
    import dave.config as config

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm, "LLM_PROVIDER", "ollama")
