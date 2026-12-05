# D.A.V.E. local

A free, offline-first take on a desktop AI agent. No AI subscription, no API keys.
Brain = a local model through Ollama. Hands = files, shell, web search, its own Chrome.

## Install (macOS)
    cd dave-local
    ./setup.sh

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
list_dir, read_file, write_file (create/replace), append_file (add to the end), run_shell,
web_search, fetch_url (read a page without the browser), browser_* (own Chrome), remember.

## Tests
    pip install -r requirements-dev.txt
    pytest
Tests run in a throw-away home folder and never touch ~/.dave or your workspace.

## Safety
- Writing files, shell commands, and clicking things like "buy/send/submit" always ask first.
- Files are limited to your home folder; ~/.ssh, ~/.aws, keychains etc. are blocked.
- Overwriting an existing file is labelled OVERWRITE in the confirmation; Telegram attachments get a unique safe name in `inbox/`.
- The browser uses its own profile in ~/.dave, not your normal Chrome.

## Honest limits
Local 4B-14B models are much weaker than Claude/Codex: expect mistakes on long multi-step jobs.
Better results: bigger model (`DAVE_MODEL=qwen3:14b` or `qwen3:32b`), smaller tasks, clear instructions.
Memory (chats + facts) lives in ~/.dave/memory.db; `/facts` and `/forget <id>` manage it.
