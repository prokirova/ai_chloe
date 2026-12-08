"""Общая настройка тестов Chloe.

Две вещи:

1. Каждый тест работает в одноразовой домашней папке, поэтому настоящие
   ~/.dave и рабочий каталог не затрагиваются (как и раньше).

2. Совместимость со старыми тестами. Раньше агент вызывал ollama.chat()
   напрямую, теперь он идёт через dave.llm.chat(), который возвращает
   пару (ответ, сообщение_для_истории). Файлы test_agent.py,
   test_completion.py, test_grounding.py и test_reporting.py до сих пор
   подменяют dave.agent.ollama.chat старым способом. Ниже — адаптер,
   который оставляет такую подмену рабочей, чтобы не переписывать
   четыре файла тестов сразу.

   Когда старые тесты будут переведены на dave.llm (как это уже сделано
   в test_toolcall.py), этот блок можно удалить целиком.
"""

import json
import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="dave-tests-")
os.environ["DAVE_HOME"] = os.path.join(_tmp, ".dave")
os.environ["DAVE_WORKDIR"] = os.path.join(_tmp, "workspace")

try:  # адаптер нужен, только если пакет вообще импортируется
    import dave.agent as agent_mod
except Exception:  # noqa: BLE001 - пусть тесты сами сообщат об ошибке импорта
    agent_mod = None

if agent_mod is not None and hasattr(agent_mod, "llm_chat"):
    _real_chat = agent_mod.llm_chat

    class _LegacyModel:
        """Объект, который старые тесты патчат как agent_mod.ollama."""

        chat = None

    agent_mod.ollama = _LegacyModel()

    def _history_for(message):
        """Сообщение ассистента в формате истории (как его строит dave.llm)."""
        content = getattr(message, "content", "") or ""
        history = {"role": "assistant", "content": content}
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            history["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": json.dumps(
                            call.function.arguments, ensure_ascii=False
                        ),
                    },
                }
                for call in calls
            ]
        return history

    def _chat(messages=None, tools=None, options=None, **kwargs):
        """Один вызов модели: старый стиль подмены плюс новый контракт."""
        fake = agent_mod.ollama.chat
        if fake is None:
            return _real_chat(
                messages=messages, tools=tools, options=options, **kwargs
            )
        result = fake(
            messages=messages, tools=tools, options=options, **kwargs
        )
        if isinstance(result, tuple):
            return result
        message = getattr(result, "message", result)
        for index, call in enumerate(
            getattr(message, "tool_calls", None) or []
        ):
            if getattr(call, "id", None) is None:
                call.id = "test-call-%d" % index
        return message, _history_for(message)

    agent_mod.llm_chat = _chat
