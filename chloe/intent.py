"""Narrow a turn's capabilities only when the user's intent is explicit."""

import re
from dataclasses import dataclass

from . import APP_NAME, APP_NAME_RU

_REMOVE_DIRECTORY = re.compile(
    r"(?i)^(?:пожалуйста[, ]+|please )?(?:удали(?:те|ть)?\s+(?:папку|каталог|директорию)|"
    r"(?:delete|remove)\s+(?:the\s+)?(?:folder|directory))\b"
)


def directory_to_remove(text):
    """Only a direct, single-folder request supplies a target. Never infer one from model output."""
    text = text.strip()
    match = _REMOVE_DIRECTORY.match(text)
    if not match:
        return None
    value = text[match.end():].strip()
    quoted = re.fullmatch(r'''(?:"([^"]+)"|«([^»]+)»|'([^']+)'|`([^`]+)`)[.!]?''', value)
    if quoted:
        return next(part for part in quoted.groups() if part)
    # An incomplete or compound request needs clarification, not a guessed first word.
    return value if re.fullmatch(r"[\w./\\~:-]+", value) else ""


_FILE = re.compile(
    r"(?i)\b(?:файл\w*|таблиц\w*|ячейк\w*|книг[аеу]|папк\w*|каталог\w*|files?|workbooks?|spreadsheets?)\b"
    r"|\.(?:txt|csv|xlsx|py|json|ya?ml|html|log|md)\b"
)
_READ = re.compile(
    r"(?i)\b(?:прочти|прочитай\w*|прочитать|читай|посмотри|покажи\w*|назови\w*|проверь\w*|найди\w*|сколько|како\w*|"
    r"что|сравни\w*|проанализируй|опиши|посчитай|подсчитай|вычисли|отобрази|выведи|перечисли|"
    r"read|show|tell|find|check|compare|summarize|analyse|analyze|list|what|count|calculate)\b"
)
_EDIT = re.compile(
    r"(?i)\b(?:созда\w*|добав\w*|состав\w*|сдела\w*|подготов\w*|сгенерируй|напиши\w*|запиш\w*|"
    r"записать|допиш\w*|дополни\w*|сохран\w*|перепиш\w*|редактируй|отредактируй|исправ\w*|"
    r"заполни\w*|замен\w*|поменя\w*|измен\w*|обнов\w*|скопир\w*|перенес\w*|встав\w*|установ\w*|"
    r"постав\w*|объедини\w*|запомни\w*|удали\w*|переимен\w*|выполни\w*|запусти\w*|экспортир\w*|"
    r"write|create|save|edit|add|append|update|change|replace|delete|modify|set|fill|copy|move|run|execute|remember)\b"
)
_TARGET = re.compile(
    r"(?i)\b(?:создай(?:те)?|сохрани(?:те)?|запиши(?:те)?|допиши(?:те)?|create|save|write|append)\s+"
    r"(?:(?:в|файл|таблицу|под именем|текст в|новый|копию|результат|ответ|итог|как|file|a|the|to|as|in|into)\s+)*"
    r'(?:["«](?P<quoted>[^"»\n]+?\.[\w]{1,8})["»]|(?P<plain>[\w./\\~-]+\.(?:txt|md|log|csv|xlsx|json|py|html|ya?ml)))'
    r"(?=$|[\s,.:;!?])"
)
_NAMED = re.compile(
    r'(?i)(?:["«](?P<quoted>[^"»\n]+?\.(?:txt|csv|xlsx|py|json|ya?ml|html|log|md))["»]|'
    r"(?P<plain>[\w./\\~-]+\.(?:txt|csv|xlsx|py|json|ya?ml|html|log|md)))"
    r"(?=$|[\s,.:;!?])"
)


def named_files(text):
    """Only filenames literally supplied in this turn, in order of appearance."""
    return list(dict.fromkeys(m["quoted"] or m["plain"] for m in _NAMED.finditer(text)))


_SHEET = re.compile(r'(?i)\b(?:на\s+листе|лист|sheet)\s+(?:["«]([^"»\n]+)["»]|([a-zа-яё_][\w-]*))')
_EXTRACT = re.compile(
    r"(?i)\b(?:только (?:сам )?(?:код|номер|идентификатор)|(?:код|номер|идентификатор) без "
    r"(?:подписи|лишнего текста|пояснений)|only (?:the )?(?:code|id|identifier))\b"
)
IDENTIFIER = re.compile(r"(?<![\w.-])(?=[\w-]*\d)[\w]+(?:-[\w]+)*(?!\w|\.\d)")


def extracted_identifier(request, events):
    """Return a single unambiguous literal from a short, complete text observation."""
    if not _EXTRACT.search(request) or not re.search(
        r"(?i)\b(?:прочт\w*|прочита\w*|из|read|from)\b", request
    ):
        return None
    observations = {e["result"].strip() for e in events if e["ok"] and e["name"] == "read_file"}
    if len(observations) != 1:
        return None
    body = observations.pop()
    if len(body) > 250 or "\n" in body or "[...truncated" in body:
        return None
    candidates = set(IDENTIFIER.findall(body))
    return candidates.pop() if len(candidates) == 1 else None


_WRITE_REPORT = re.compile(
    r"(?i)\b(?:создал[аи]?|создан[аоы]?|записал[аи]?|записан[аоы]?|сохранил[аи]?|сохран[её]н[аоы]?|"
    r"изменил[аи]?|измен[её]н[аоы]?|обновил[аи]?|обновл[её]н[аоы]?|дописал[аи]?|добавил[аи]?|"
    r"удалил[аи]?|скопировал[аи]?|created|saved|wrote|written|changed|updated|appended|deleted)\b"
)
_DRAFT = re.compile(
    r"(?i)\b(?:набросай|составь|предложи|подготовь|напиши|придумай|сделай|создай|draft|write|suggest|make)"
    r"\s+(?:\w+\s+){0,4}(?:план|пост|текст|эссе|рассказ|стих\w*|пример|слоган|девиз|приветствие|заголовок|идею|сочинение|конспект|список|имя|название|ответ|"
    r"plan|post|story|essay|poem|example|summary)\b"
)
_CHAT = re.compile(
    r"(?i)\b(?:в ответе|в чате|из (?:этого |следующего )?текста|по привед[её]нному тексту|"
    r"ответь (?:лишь|только)|объясни|обьясни|переведи на|сократи текст|"
    r"как тебя (?:зовут|звать)|кто тебя (?:создал\w*|разработал\w*)|explain|reply in chat|translate into)\b"
)
_RESOURCE = re.compile(
    r"(?i)\b(?:сохран\w*|запис\w*|запиш\w*|допиш\w*|запомни\w*|памят\w*|вспомни\w*|"
    r"прочит\w*|прочти|найди\w*|проверь\w*|откро\w*|отправ\w*|запусти\w*|приложени\w*|"
    r"обнови\w*|внеси|измен\w*|выгрузи|экспорт\w*|интернет\w*|сайт\w*|excel|word|блокнот\w*|"
    r"search|find|open|send|run|save|remember|file|export|read|append|write to)\b|https?://"
)
SINGLE_NUMBER = re.compile(
    r"(?i)\b(?:нужно одно число|только число|одним числом|just one number|only the number)\b"
)
_NUMBER_ONLY = re.compile(
    r"(?i)\b(?:только (?:число|цифр\w*|результат)|одним числом|(?:only|just) (?:the )?(?:result|number))\b"
)
NO_SAVE = re.compile(
    r"(?i)\b(?:без (?:сохранения|записи на диск|создания файлов)|"
    r"ничего не (?:записывай|сохраняй|создавай|меняй)|"
    r"не (?:сохраняй|записывай|создавай)(?:те)? (?:ничего|на диск|файлы|файл)|"
    r"сохранять не (?:надо|нужно)|without saving|do not (?:write|save)|don't (?:write|save))\b"
)
_WRITE_INTENT = re.compile(
    r"(?i)\b(?:сохрани(?:ть|те)?|запиши(?:те)?|перезапиши|допиши|добавь|измени|исправь|"
    r"дополни|замени|поменяй|сделай копию|заполни|протяни|save|append|overwrite|replace|fill)\b"
)


def explicit_write(text):
    """Unexpected writes still need confirmation even if a model can select file tools."""
    return bool(_WRITE_INTENT.search(text) or _FILE.search(text) and _EDIT.search(text))


_ASK_HERE = re.compile(
    r"(?i)\b(?:спроси(?:те)?(?:\s+меня)?\s*[,:\u2014]|зад(?:ай|айте) (?:мне )?вопрос\b|ask me (?:if|whether)\b)"
)
_INLINE = re.compile(
    r"(?i)\b(?:в (?:нашем )?черновике|только в беседе|в предложении|в этой фразе|в данном примере|"
    r"в строке текста|в (?:этой )?реплике|в сообщении выше|в примере кода|посмотри на код|in this (?:sentence|draft))\b"
)
_SHORT_REPLY = re.compile(
    r"(?i)(?:да|нет|(?:так и )?сделай(?: это| нормально)?|исправь(?: это)?|переделай|не то|"
    r"я же просил[а]? другое|а теперь другое|добавь ещ[её]|попробуй ещ[её](?: раз)?|"
    r"продолжай|верни как было|отмени последнее действие|почему (?:это )?не работает|ты уверен[а]?|"
    r"yes|no|try again|continue|undo|fix it|why doesn't it work)[?!.…]*"
)
_WRITTEN = re.compile(r"(?i)(?:«[^»]+»|\"[^\"\n]+\"|\x60[^\x60]+\x60|\b\w+\([^)]*\))")
_NON_CHAT = re.compile(
    r"(?i)\b(?:ссылк\w*|скачай\w*|систем\w*|баз[ауые]|браузер\w*|окн[аоеу]|экран\w*|"
    r"нажм\w*|введи\w*|запуск\w*|терминал\w*|команд\w*|открой|удал\w*|перемест\w*|"
    r"вкладк\w*|каталог\w*|календар\w*|инструмент\w*|программ[уе]|тесты|проекте|"
    r"письмо|почт\w*|документ\w*|презентаци\w*|видеофайл\w*|click|browser|document|delete|window)\b"
)


def _outside_chat(text):
    if _INLINE.search(text) and _WRITTEN.search(text):
        # "Измени слово в предложении" is a text edit. Files, URLs and external actions still win.
        text = re.sub(r"(?i)\bизмен(?:и|ите)\b", "", text)
    return bool(_RESOURCE.search(text) or _FILE.search(text) or _NON_CHAT.search(text))


def personal_recall_only(text):
    """Match a single personal recall question, never a request to research or take action."""
    match = re.fullmatch(
        r"(?i)(?:а\s+)?(?:(?:ты|вы)\s+)?(?:помнишь|помните|вспомни(?:те)?)\s*,?\s*"
        r"([^?!;.\n]{1,160})[?.!]*(?:\s+если нет,?\s+(?:так и )?скажи(?:те)?[.!]*)?",
        text.strip(),
    )
    if not match:
        return False
    subject = match[1]
    return bool(
        re.search(r"(?i)\b(?:я|меня|мне|мы|нас|мо[еёийяю]|мое(?:го|му|й)|мои(?:х|ми?)|наш\w*)\b", subject)
        and not (_outside_chat(subject) or _EDIT.search(subject))
        and not re.search(r"(?i)\b(?:и|затем|потом|если|иначе|дай|расскажи|объясни|подскажи)\b", subject)
    )


def quoted_case(text, history):
    """Only case conversions of a single supplied literal, never a guess at an arbitrary rewrite."""
    if re.fullmatch(r"(?i)(?:да|сделай(?: это)?|yes|do it)[.!]?", text.strip()):
        if not history or history[-1]["role"] != "assistant" or "?" not in history[-1]["content"]:
            return None
        text = next((msg["content"] for msg in reversed(history) if msg["role"] == "user"), "")
    if _outside_chat(text) or re.search(
        r"(?i)\b(?:не|перв\w* букв\w*|инициал\w*|кроме|только начал\w*|not|except)\b", text
    ):
        return None
    upper = re.search(
        r"(?i)\b(?:заглавными буквами|прописными буквами|в верхн\w* регистр\w*|uppercase|all caps)\b", text
    )
    lower = re.search(r"(?i)\b(?:строчными буквами|в нижн\w* регистр\w*|lowercase)\b", text)
    if bool(upper) == bool(lower):
        return None
    values = re.findall(r'«([^»\n]+)»|"([^"\n]+)"', text)
    if len(values) != 1:
        return None
    value = "".join(values[0])
    return value.upper() if upper else value.lower()


def _revising_draft(text):
    return bool(
        _INLINE.search(text)
        and _WRITTEN.search(text)
        and re.search(r"(?i)\b(?:замени(?:те)?|поменяй(?:те)?|исправь(?:те)?|вместо|replace|rename)\b", text)
        and not _outside_chat(text)
    )


def _undo_literal(text, reply, history):
    """Correct an echoed replacement only when the exact original is in the user's last edit."""
    if len(history) < 2 or not re.fullmatch(
        r"(?i)(?:верни как было|отмени последнее действие|undo)[.?!…]*", text.strip()
    ):
        return None
    request, response = history[-2:]
    if request["role"] != "user" or response["role"] != "assistant":
        return None
    source = request["content"]
    if not _revising_draft(source):
        return None
    quoted = list(re.finditer(r'«([^«»\n]+)»|"([^"\n]+)"', source))
    if len(quoted) != 2 or not re.search(
        r"(?i)\b(?:на|with|to)\s*$", source[quoted[0].end() : quoted[1].start()]
    ):
        return None
    original, replacement = (m[1] or m[2] for m in quoted)
    if (
        replacement in response["content"]
        and reply.strip(' \n\t.*!«»"') == replacement
        and not re.search(r"(?i)\b(?:не|вместо|not|instead)\b", source[: quoted[1].start()])
    ):
        return original
    return None


def _draft_continuation(text, history):
    """Bind edits to the immediately preceding draft, never to an older file in the session."""
    if re.search(
        r"(?i)\b(?:ответь|отвечай)(?: \w+){0,3} (?:заголовком|названием|вариантом|формулировкой|"
        r"текстом|абзацем|репликой|предложением|строкой|пунктом|списком)\b",
        text,
    ):
        return True
    if len(history) < 2 or history[-1]["role"] != "assistant" or history[-2]["role"] != "user":
        return False
    previous = history[-2]["content"]
    return bool(
        _DRAFT.search(previous)
        and not _outside_chat(previous)
        and re.search(
            r"(?i)\b(?:впиши|добавь|вставь|включи|впишите|добавьте|вставьте|включите)\s+"
            r"(?:туда|сюда|в (?:него|не[её]|них|этот текст|этот список))\b",
            text,
        )
    )


def conversation_instruction(text, history):
    """Recognize requests to work on chat text without treating 'yes' as permission to act."""
    if _introduction(text):
        if re.search(r"[а-яё]", text, re.I):
            return "Поприветствуй собеседника кратко по-русски, от женского лица. Сохрани написание имени."
        return "Reply briefly in English. Greet the user, keeping their name exactly as written."
    # A reply format or a reference to the current draft takes precedence over
    # ambiguous nouns such as "команда". Explicit destinations still require tools.
    if not (_FILE.search(text) or _RESOURCE.search(text)) and _draft_continuation(text, history):
        return (
            "Revise the preceding draft in this chat. Keep its subject and include the requested details. "
            "Return only the updated text. Never change any file or application."
        )
    if _outside_chat(text):
        return ""
    if time_interval(text, history) is not None and not _EDIT.search(text):
        return "Give one verified elapsed time. Include a calculation only if requested."
    if (
        re.search(r"(?i)\b(?:объясни(?:те)?|расскажи(?:те)?|explain)\b", text)
        and re.search(
            r"(?i)\b(?:на примере|с примером|на примерах|using (?:an )?example|with an example)\b", text
        )
        and not _EDIT.search(text)
    ):
        return (
            "Start with a short, plain-language definition of the concept and how it works. "
            "Then demonstrate it step by step on the user's actual example. Keep the requested format."
        )
    if _ASK_HERE.search(text):
        return (
            "Preserve the exact operation, wording and formatting requirement from the user. "
            "Ask the user the requested question directly. If asked whether to do something, "
            "ask one yes/no question. No introduction or advice. Wait for their answer."
        )
    if _revising_draft(text):
        return (
            "Edit the supplied text directly in the conversation. Return the revised fragment only. "
            "For a renamed item, return just the new name exactly as written. "
            "The passage is complete. Omit acknowledgements, file and memory status."
        )
    if _INLINE.search(text) and _WRITTEN.search(text):
        return (
            "The supplied text or code is the entire relevant excerpt. Work directly in chat. "
            "For a replacement, give the revised text with the supplied new value. "
            "Do not request the complete document. For a spelling correction quote the original "
            "and corrected word exactly. Only add an explanation if requested."
        )
    if _DRAFT.search(text):
        return (
            "Give the requested draft directly, including every requested topic. "
            "Start with its content. Omit greetings, status reports and claims about actions."
        )
    if not history or not _SHORT_REPLY.fullmatch(text.strip()):
        return ""
    previous = next((msg["content"] for msg in reversed(history) if msg["role"] == "user"), "")
    answer = history[-1]["content"] if history[-1]["role"] == "assistant" else ""
    if not previous or not answer:
        return ""
    # Resolve a textual undo from the last user instruction. An unsolicited mention of a file
    # or memory by the assistant cannot turn a draft into an external action.
    if _revising_draft(previous) and re.match(r"(?i)^(?:верни|отмени|undo)\b", text):
        return (
            "Return the original text that preceded the user's last revision. Use the user's "
            "previous message as the source, not a tool. Output only the original fragment."
        )
    # Commands mentioned inside a draft are text, not permissions. Keep a response to
    # an explicit action question (e.g. "Save this file?" / "yes") on the normal route.
    revise = _DRAFT.search(previous) and re.fullmatch(
        r"(?i)(?:сделай нормально|переделай|не то|исправь(?: это)?|попробуй ещ[её](?: раз)?|fix it|try again)[?!.…]*",
        text.strip(),
    )
    if _outside_chat(previous) or (not revise and _outside_chat(answer)):
        return ""
    if not (
        _WRITTEN.search(previous)
        or _DRAFT.search(previous)
        or _ASK_HERE.search(previous)
        or _INLINE.search(previous)
        or _CHAT.search(previous)
        or re.search(
            r"(?i)\b(?:список|вопрос|перечисляй|посчитай|сколько|пример|заголовок|идею|приветствие)\b",
            previous,
        )
    ):
        return ""
    if re.fullmatch(r"(?i)(?:ты )?уверен[а]?[?!.]*", text.strip()):
        return (
            "Check the preceding answer independently. Show the calculation or evidence briefly. "
            "If the answer is unchanged, confirm it without suggesting it was a mistake."
        )
    if quoted_case(text, history):
        return "Apply the previously requested case to every letter of the quoted string. Reply only with the result."
    return (
        "The last message continues the previous exchange. Work on the actual text, question, or "
        "example already given here. Follow the latest instruction directly. Preserve the subject and "
        "specific constraints. For a correction give the corrected text. For an undo show the previous "
        "version. For a question about an error explain its cause in the supplied example."
    )


_DIALOG = re.compile(
    r"(?i)\b(?:назови|как (?:(?:меня|его|е[её]|тебя) )?зовут|каким стало|кто|котор\w+ из|сколько|напомни (?:имя|название)|"
    r"в самом начале|перв\w* сообщени\w*|what was|who is|first message)\b"
)
MODEL_STATUS = re.compile(
    r"(?i)(?:скажи(?:те)?[ ,]+|подскажи(?:те)?[ ,]+)?(?:"
    r"какая (?:у тебя )?(?:(?:сейчас|щас) )?(?:языковая )?модель"
    r"(?: (?:сейчас |у тебя )?(?:работает|активна|запущена|используется))?"
    r"|на какой (?:языковой )?модели (?:ты )?(?:сейчас )?работаешь"
    r"|какую (?:языковую )?модель (?:ты )?(?:сейчас )?используешь"
    r"|(?:which|what) model are you (?:running|using)"
    r")(?: и где (?:она )?(?:работает|запущена)| and where is it running)?"
    r"[.?!]*(?:\s+кратко[.!]?)?"
)
PERSON_NAME = re.compile(
    r"(?i)\b(?:как (?:(?:меня|его|е[её]|их|вас) )?зовут|"
    r"(?:мо[её]|его|е[её]|их|ваше) имя|what(?:'s| is| was) (?:my|his|her|their) name)\b"
)
_MY_NAME = re.compile(
    r"(?i)(?:напомни(?:те)?[ ,]+)?(?:как меня (?:зовут|звать)|(?:какое )?мо[её] имя|"
    r"what(?:'s| is| was) my name)(?: (?:в (?:этом|нашем) (?:разговоре|чате|диалоге)|in this chat))?[?.!]*"
)
_INTRO = re.compile(
    r"(?i:(?:(?:привет|здравствуйте|hi|hello)[!,.\s]+)?"
    r"(?:меня зовут|мо[её] имя|my name is)(?:[ \t]*[-—:][ \t]*|[ \t]+))"
    r"([A-ZА-ЯЁ][a-zа-яё]+(?:-[A-ZА-ЯЁ][a-zа-яё]+)*)\s*(?=$|[.!])"
)


def _introduction(text):
    """Only an introduction, optionally followed by a request for privacy."""
    line = text.strip()
    intro = _INTRO.match(line)
    if not intro:
        return False
    tail = line[intro.end() :].strip(" .!")
    return not tail or bool(
        re.fullmatch(
            r"(?i)(?:(?:в (?:долгую )?память )?не сохраняй(?:те)?(?: это)?(?: в (?:долгую )?память)?"
            r"|(?:no need to|don’t|don't|do not) save(?: (?:this|it))?)",
            tail,
        )
    )


_GREETING_AGREEMENT = re.compile(
    r"(?i)^(\s*(?:(?:привет|здравствуй(?:те)?)(?:,? [\w-]+)?[.!,]\s*)?"
    r"(?:(?:я|очень|тоже) )*)(рад|готов)(?= (?:знакомству|познакомиться|помочь|видеть)\b)"
)


def _introduced_name(text, history):
    """Use only the latest unambiguous first-person introduction for a name-only question."""
    if not _MY_NAME.fullmatch(text.strip()):
        return None
    for message in reversed(history):
        if message["role"] != "user":
            continue
        line = message["content"].strip()
        match = _INTRO.match(line)
        if re.search(
            r"(?i)\b(?:меня зовут|мо[её] имя|зови(?:те)? меня|называй\w* меня|"
            r"забудь\w*|my name|call me|forget)\b",
            line[match.end() :] if match else line,
        ):
            return None
        if match:
            return match[1]
    return None


BEGINNING = re.compile(
    r"(?i)\b(?:в (?:самом )?начале|перв\w* сообщени\w*|перв\w* запрос\w*|first (?:message|request)|at the beginning)\b"
)
CAPABILITIES = re.compile(
    r"(?i)\b(?:(?:что|чего) (?:ты )?(?:умеешь|можешь)|(?:ты )?(?:можешь|умеешь) (?:ли ты )?"
    r"(?:управлять|работать с)|твои возможности|what can you do|can you control)\b"
)
_TIME = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")


def time_interval(text, history):
    """Provide arithmetic evidence for two explicit clock times in the same day."""
    if not re.search(r"(?i)\b(?:сколько минут|how many minutes)\b", text) or not re.search(
        r"(?i)\b(?:между|прошло|спустя|разница|(?:от|с) \d{1,2}:\d{2} до|between|elapsed|from)\b", text
    ):
        return None
    clocks = _TIME.findall(text)
    previous = ""
    if len(clocks) == 1 and re.search(r"(?i)\b(?:между|прошло|спустя|between|elapsed)\b", text):
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        clocks = _TIME.findall(previous) + clocks
    if len(clocks) != 2 or re.search(
        r"(?i)\b(?:завтра|вчера|послезавтра|дней|суток|часовой пояс|перерыв\w*|том же|"
        r"на следующий день|tomorrow|yesterday|days?|breaks?|utc|gmt)\b",
        previous + " " + text,
    ):
        return None
    start, end = (int(h) * 60 + int(m) for h, m in clocks)
    if end < start:
        return None
    return end - start


def concise_interval(text, reply, minutes):
    """Keep one verified total when an answer gives conflicting minute counts."""
    if (
        re.search(
            r"(?i)\b(?:поясн\w*|объясн\w*|покаж\w*|распиш\w*|расч[её]т\w*|"
            r"почему|подробн\w*|explain|show|steps?|why)\b",
            text,
        )
        or text.count("?") > 1
    ):
        return reply
    if not re.search(rf"(?<![:\d]){minutes}(?![:\d])", reply):
        return reply
    if _NUMBER_ONLY.search(text):
        return str(minutes)
    amounts = re.findall(r"(?i)(?<![:\d])(\d+)\s*\*{0,2}\s*(?:мин\w*|minutes?)\b", reply)
    if any(v != str(minutes) for v in amounts):
        if re.search("[а-яё]", text, re.I):
            return f"Разница в минутах — {minutes}."
        return f"Elapsed minutes: {minutes}."
    return reply


def answer_only(text, *, conversation=False):
    """Constrain drafts and explanations without blocking a mixed request to save or research."""
    if NO_SAVE.search(text):
        text = NO_SAVE.sub("", text)
    # A counted stationery item in an arithmetic question is not a request to open Notepad.
    if conversation and re.search(r"(?i)\bсколько\b", text):
        text = re.sub(r"(?i)\b(?:\d+|один|два|три|четыре)\s+блокнот(?:а|ов)?\b", "", text)
    return bool(
        (
            _DRAFT.search(text)
            or _CHAT.search(text)
            or _NUMBER_ONLY.search(text)
            or (
                conversation
                and (_DIALOG.search(text) or _MY_NAME.fullmatch(text.strip()))
                and not _EDIT.search(re.sub(r"(?i)\bисправлени[ея]\b", "", text))
            )
        )
        and not (_RESOURCE.search(text) or _FILE.search(text))
    )


def opening_title(text, history):
    """Quote a unique title with its original label, without equating different roles."""
    if not (
        BEGINNING.search(text)
        and re.search(r"(?i)\b(?:названи\w*|называл\w*|называется)\b", text)
        and not re.search(r"(?i)\b(?:не|только|лишь|без|измени|переименуй)\b", text)
    ):
        return None
    opening = next((msg["content"] for msg in history if msg["role"] == "user"), "")
    labels = re.findall(
        r"(?i)\b(название\s+[\w-]{2,32})\s*[—–:-]\s*"
        r"(«[^«»\n]{1,70}»|[\w-]+(?: [\w-]+){0,5})(?=[.!?,;\n]|$)",
        opening,
    )
    if len(labels) != 1:
        return None
    label, value = labels[0]
    return label, value.strip("«»")


def concise_read_result(text, reply):
    """Keep the explicit result of one final equation, never an arbitrary number from the source."""
    if not SINGLE_NUMBER.search(text) or re.search(
        r"(?i)\b(?:объясн\w*|покажи|распиш\w*|explain|show)\b", text
    ):
        return reply
    if re.search(
        r"(?i)[?⚠❌]|\b(?:не|нет|если|ошиб\w*|возможно|пример\w*|warning|cannot|error|if|maybe)\b",
        reply,
    ):
        return reply
    prefix, _, line = reply.strip().replace("**", "").rpartition("\n")
    # Some models repeat the result on a separate line. Only accept matching values.
    labelled = re.fullmatch(r"(?i)(?:ответ|итог|результат|answer|result):\s*([+−-]?\d+(?:[.,]\d+)?)\.?", line)
    if labelled:
        if not prefix:
            return labelled[1]
        prefix, _, line = prefix.rstrip().rpartition("\n")
    if "=" in prefix or any(sign in prefix for sign in ("≈", "±", "≠")):
        return reply
    equation = re.fullmatch(
        r"(?:[^\d=:\n]{1,60}:\s*)?[\d(−+-][\d.,()+*/×÷−= -]*=\s*([+−-]?\d+(?:[.,]\d+)?)\.?",
        line.strip(),
    )
    if not equation or (labelled and labelled[1] != equation[1]):
        return reply
    return equation[1]


def format_reply(text, reply, *, history=()):
    """Apply unambiguous output formatting, without inventing a missing value."""
    if _introduction(text) or re.fullmatch(r"(?i)(?:привет|здравствуй(?:те)?|hi|hello)[!. ]*", text.strip()):
        reply = _GREETING_AGREEMENT.sub(r"\1\2а", reply, count=1)
    if (
        re.search(r"(?i)\b(?:как тебя (?:зовут|звать)|тво[её] имя|your name)\b", text)
        and re.search(r"(?i)\b(?:русск\w*|russian)\b", text)
        and re.search(r"(?i)\b(?:англ\w*|english)\b", text)
    ):
        for given, missing in ((APP_NAME, APP_NAME_RU), (APP_NAME_RU, APP_NAME)):
            if given in reply and missing not in reply:
                return re.sub(rf"\b{re.escape(given)}\b", f"{given} ({missing})", reply, count=1)
    if history and (title := opening_title(text, history)):
        label, value = title
        if value.casefold() not in reply.casefold() and len(value) <= 70:
            return f"{reply.rstrip()}\n\nВ первом сообщении указано «{label} — {value}»."
    if history and (original := _undo_literal(text, reply, history)):
        return original
    if history and (name := _introduced_name(text, history)):
        # Keep a natural address when it agrees. Never infer a surname from an introduction.
        address = reply.strip(' \n\t.*!«»"')
        if not re.fullmatch(r"(?i)(?:(?:тебя|вас) зовут |your name is )?" + re.escape(name), address):
            return name
    expected = None if _ASK_HERE.search(text) else quoted_case(text, history)
    if expected and reply.strip(' \t\r\n*«»".').casefold() == expected.casefold():
        return expected
    if expected and "\n" not in reply.strip() and len(expected) <= 500:
        # Keep a short optional label, without modifying narrative text, code or multiple literals.
        labelled = re.fullmatch(
            r'([^:\n]{1,48}:\s*[*«"]*|[^«"\n]{0,48}[«"])(' + re.escape(expected) + r')([*»".! ]*)',
            reply,
            re.I,
        )
        if labelled:
            return labelled[1] + expected + labelled[3]
    if _NUMBER_ONLY.search(text):
        equation = re.fullmatch(r"[\s\d.,()+*/×÷−-]+=\s*([+−-]?\d+(?:[.,]\d+)?)\s*\.?", reply)
        if equation:
            return equation[1]
    return reply


def _copy_request(text):
    """Bind an explicit copy destination. Bind bytes only for a verbatim copy."""
    paths = list(_NAMED.finditer(text))
    if len(paths) != 2:
        return None
    a, b = paths
    source, target = (m["quoted"] or m["plain"] for m in paths)
    ext = source.rsplit(".", 1)[-1].lower()
    if ext == "xlsx" or not target.lower().endswith("." + ext) or source == target:
        return None
    shape = text[: a.start()] + " SRC " + text[a.end() : b.start()] + " DST " + text[b.end() :]
    shape = " ".join(shape.split()).strip(" .!")
    if re.fullmatch(
        r"(?i)(?:пожалуйста,? |please )?(?:скопируй(?:те)?|copy) (?:файл |file )?SRC (?:в|как|to|as) "
        r"DST ?,? (?:(?:но|затем|а|и|but|then|and) )*(?:(?:только |лишь )?в копии|in the copy) .+",
        shape,
    ):
        # Editing the copy may change its contents, never the input file.
        return None, target
    if re.fullmatch(
        r"(?i)(?:пожалуйста,? |please )?(?:"
        r"(?:скопируй(?:те)?|copy|сделай копию|создай копию) (?:файл[а]? |file )?SRC (?:в|как|под именем|to|as) "
        r"|(?:прочти|прочитай(?:те)?|открой|read) (?:файл |file )?SRC ?,? (?:и |потом |затем |then |and )*"
        r"(?:создай|сделай|сохрани|create|make|save) (?:точную копию|копию|(?:a )?copy) (?:в |как |as )?"
        r")DST(?: с тем же (?:текстом|содержимым)| без изменений| без правок| unchanged)?"
        r"(?: ?,? (?:и |затем |потом |and |then )*(?:проверь(?:те)?|verify|check)"
        r"(?: копию| ?,? что (?:она|копия|файл) читается| (?:the )?copy)?)?",
        shape,
    ):
        return source, target
    return None


@dataclass(frozen=True)
class FileIntent:
    read_only: bool = False
    target: str | None = None
    source: str | None = None
    copy_from: str | None = None
    sheet: str | None = None
    cell: str | None = None

    @classmethod
    def parse(cls, text):
        if not _FILE.search(text):
            return cls(read_only=bool(NO_SAVE.search(text)))
        if copy := _copy_request(text):
            return cls(target=copy[1], copy_from=copy[0])
        affirmative = re.sub(
            r"(?i)\b(?:ничего не|не|не нужно|do not|don't|without)\s+\w+|\bбез (?:правок|изменений)\b",
            "",
            text,
        )
        paths = named_files(text)
        single = next(iter(paths)) if len(paths) == 1 else None
        sheet = cell = None
        if single and single.lower().endswith(".xlsx"):
            sheets = {a or b for a, b in _SHEET.findall(text)} - {"в", "с", "из", "вместо", "на", "для"}
            sheet = next(iter(sheets)) if len(sheets) == 1 else None
            match = re.search(r"(?i)\b(?:только|only)\s+(?:ячейк[уи]\s+|cell\s+)?([a-z]{1,3}\d{1,7})\b", text)
            cell = match[1].upper() if match else None
        if NO_SAVE.search(text) or _READ.search(text) and not _EDIT.search(affirmative):
            source = (
                single
                if re.search(r"(?i)\b(?:прочти|прочитай\w*|прочитать|открой|покажи|read|open|show)\b", text)
                else None
            )
            return cls(read_only=True, source=source, sheet=sheet)
        match = _TARGET.search(affirmative)
        # A request can name several sources before a single explicit destination.
        # Avoid imposing a single target on requests for several edits or outputs.
        if match and (
            len(paths) == 1
            or not _EDIT.search(affirmative[: match.start()])
            and not _NAMED.search(affirmative, match.end())
        ):
            return cls(target=match["quoted"] or match["plain"], sheet=sheet, cell=cell)
        return cls(target=single if sheet or cell else None, sheet=sheet, cell=cell)

    def claims_write(self, reply):
        # A description of existing file contents isn't a claim of a new write.
        existing = re.sub(
            r"(?i)\b(?:в файле|в документе|в ячейке|там)\s+(?:\S+\s+)?записан[оаы]?\b", "", reply
        )
        return self.read_only and bool(_WRITE_REPORT.search(existing))
