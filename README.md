# Chloe AI 0.6.0 · Agent Platform · Alpha

Локальный ассистент и агент для работы с репозиториями на Windows и macOS. Имя пакета Python — `dave`.

- [Локальный сервер, сессии, фоновые задания и MCP](STAGE5.md)
- [Работа с проектами, тестами и откатом](STAGE4.md)
- [Установка, смена моделей и восстановление задач](STAGE3.md)
- [Проверка режима программирования на реальных моделях](benchmarks/stage4/README.md)
- [Сравнение OCC-4B, Ornith и NeoHorse на Stage 3](benchmarks/README.md)
- [Как воспроизвести сравнение моделей](STAGE3.md#benchmark)

## Agent Platform

В активированном окружении обновите зависимости и запустите сервер из корня нужного проекта.

```sh
python -m pip install -r requirements-dev.txt
python -m dave serve --project .
```

Во втором терминале с тем же окружением и каталогом выполните `python -m dave connect --project .`. Команда `/tree` покажет файлы даже без модели. Для обычного чата используйте `python -m dave connect`. Выбор модели и разрешённых каталогов описан в [Stage 5](STAGE5.md).

## Coding Agent

Для автономной работы без сервера используйте прежний запуск.

```sh
python -m pip install -r requirements-dev.txt
python -m dave code .
```

Точка обозначает текущий каталог. Можно указать путь к другому репозиторию или в обычном чате выполнить `/project путь`. Сначала откроется Plan. Попробуйте `/plan Изучи устройство проекта и предложи план исправления`, затем `/build Выполни план и прогони тесты`. Для проверки результата используйте `/diff`, для возврата к исходным файлам — `/rollback`. Список команд открывается через `/help`.

Для тестов и терминала выбирайте только доверенные проекты. Дочерние процессы работают с правами пользователя. Подробности приведены в [описании разрешений](STAGE4.md#разрешения).

## Windows
    .\setup.ps1
    .\.venv\Scripts\python.exe -m dave

## Install (macOS)
    bash setup.sh

Python 3.12 is used (installed via Homebrew if missing). Voice transcription is optional:
`pip install -r requirements-voice.txt` (if that fails, everything except voice messages still works).

## Run
    source .venv/bin/activate
    python -m dave            # terminal chat
    python -m dave telegram   # Telegram bot (text + voice)

## Telegram
1. Message @BotFather, create a bot, copy the token.
2. Message @userinfobot to get your numeric id.
3. Put both in `.env` (TELEGRAM_TOKEN, TELEGRAM_ALLOWED_ID). Only that id can use the bot.

## Source-only mode
If you write "use only the official documentation", "don't answer from memory", "use only this page" (and similar),
Chloe will not answer until a tool has really retrieved text, checks that long quotations exist in that text,
and otherwise says "Not verified from the source".

## Tools the agent has
Chloe sends the local model a selection of tools for each request. It can use `select_tools`
to enable files, spreadsheets, web browsing, desktop control, shell commands or memory.
For dependent actions, `plan_task` records the remaining tools in order. The agent supplies
arguments when each step runs. A failed check pauses dependent actions
so the model can inspect the result, retry a read or revise the plan.

The agent checks saved data and reads the screen after desktop input. When space runs low,
it keeps relevant excerpts of earlier messages and condenses completed tool exchanges.

## Tests
    pip install -r requirements-dev.txt
    pytest
Tests run in a throw-away home folder and never touch ~/.dave or your workspace.

## Safety in personal assistant mode
- Creating files, appending text, and editing Excel cells proceed directly unless you ask for confirmation. Replacing a whole file, shell commands, and risky actions such as clicking "buy/send/submit" ask first.
- Files are limited to your home folder; ~/.ssh, ~/.aws, keychains etc. are blocked.
- Overwriting an existing file is labelled OVERWRITE in the confirmation; Telegram attachments get a unique safe name in `inbox/`.
- The browser uses its own profile in ~/.dave, not your normal Chrome.

## Honest limits
Local 4B-14B models are much weaker than Claude/Codex: expect mistakes on long multi-step jobs.
Better results: bigger model (`DAVE_MODEL=qwen3:14b` or `qwen3:32b`), smaller tasks, clear instructions.
Chats and saved facts live in `~/.dave/memory.db`. Ask Chloe to remember a fact to make it
available across sessions. `recall` searches saved facts and earlier messages in the current
session by keyword. `/new` clears the current chat. `/facts` lists saved facts and `/forget <id>` removes one.
