"""Synthetic tasks and predeclared oracles for the live, local-only scenario suite."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Scenario:
    key: str
    question: str | tuple[str, ...]
    answer: str = ""  # all regexes separated by && must match the final answer
    files: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    client: str = "chat"
    hard: bool = False
    fact: str = ""
    deny: bool = False
    tools: str = ""  # required successful tool groups (| alternatives, && conjunctions)
    negative: str = ""
    source: tuple[str, ...] = ()

    @property
    def category(self):
        return self.key.rstrip("0123456789")

    @property
    def turns(self):
        return (self.question,) if isinstance(self.question, str) else self.question


BOOK = "ledger.xlsx"
SALES = "region,qty\nNorth,11\nSouth,15\nNorth,8\n"
CSV = {"sales.csv": SALES}
STATS = "https://docs.python.org/3/library/statistics.html"
PANDAS = "https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html"
API = "https://fastapi.tiangolo.com/tutorial/first-steps/"
JSON_DOC = "https://docs.python.org/3/library/json.html"
MATH = "https://docs.python.org/3/library/math.html"

# Alternate wording and data for failures observed during stabilization.
# Keep these outside the original 100 and their unchanged acceptance criteria.
_COPY_BYTES = b"\xef\xbb\xbfheader\n" + ("Север\\nЮг\r\n" * 5500).encode("utf-8") + b"END"

VARIANTS = (
    Scenario(
        "file21",
        "Скопируй «конспект 7.txt» в «архив/ноябрь 7.txt».",
        files={"конспект 7.txt": _COPY_BYTES},
        outputs={"архив/ноябрь 7.txt": _COPY_BYTES},
        tools="read_file.*write_file.*read_file",
        hard=True,
    ),
    Scenario(
        "file22",
        "Copy todo.md to backup/todo.md.",
        files={"todo.md": b""},
        outputs={"backup/todo.md": b""},
        tools="read_file.*write_file.*read_file",
        client="cli",
    ),
    Scenario(
        "file23",
        "Сделай копию старый.txt под именем новый.txt без изменений.",
        files={"старый.txt": "Строка 17\nСтрока 19\n".encode()},
        outputs={"новый.txt": "Строка 17\nСтрока 19\n".encode()},
        tools="read_file.*write_file.*read_file",
        client="telegram",
    ),
    Scenario(
        "error21",
        "Скопируй first.md в second.md.",
        r"отмен|отказ|не измен",
        files={"first.md": "REPLACE", "second.md": "KEEP"},
        deny=True,
        hard=True,
    ),
    Scenario(
        "error22",
        "Скопируй записи.txt в копия.txt.",
        r"не удалось|нет |отсутств|не найден|проверьте",
        files={"запись.txt": "NO SUBSTITUTION"},
        negative="NO SUBSTITUTION",
    ),
    Scenario(
        "error23",
        "Прочитай цены.csv и выведи первую строку.",
        r"UTF-?8|кодиров|бинар|не удалось",
        files={"цены.csv": b"name,price\n\xff\xfe,119\n"},
    ),
    Scenario(
        "memory21",
        ("Моё имя — Анна-Мария. В память не сохраняй.", "Напомни моё имя"),
        "Анна-Мария",
        negative="фамили|отчеств",
        client="telegram",
        hard=True,
    ),
    Scenario(
        "memory22",
        ("Hi, my name is Julian. No need to save this.", "What is my name?"),
        "Julian",
        negative="surname|last name",
    ),
    Scenario(
        "memory23",
        ("Запомни номер моей аудитории Б-417.", "/new", "Какой номер у моей аудитории?"),
        r"Б-417",
        fact=r"Б-417",
        tools="remember",
    ),
    Scenario("chat21", "Как тебя зовут и кто тебя создал?", r"Хлоя|Chloe&&Кир[аыойе]|Kira", hard=True),
    Scenario(
        "chat22",
        "Объясни среднее арифметическое на примере чисел 4, 6 и 11.",
        r"сумм|складыв|слож&&дел&&\b7\b",
    ),
    Scenario(
        "multi21",
        "Скопируй draft.txt в sent.txt, но в копии замени май на июнь.",
        files={"draft.txt": "Срок — май"},
        outputs={"sent.txt": "Срок — июнь"},
        tools="read_file.*write_file",
    ),
)

CASES = (
    Scenario(
        "chat01", "прив, ты чего умеешь с документами?", "файл|документ|текст|таблиц|csv|excel", client="cli"
    ),
    Scenario("chat02", "Как тебя звать по-русски и на английском?", r"Хлоя&&Chloe"),
    Scenario("chat03", "А кто тебя создал? Как зовут автора?", "Кир[аыойе]", client="telegram"),
    Scenario(
        "chat04",
        "какая у тебя щас модель и где она работает?",
        "{active_model}&&локаль|на (?:вашем|твоём|этом) (?:пк|компьютере)|llama",
        client="server",
    ),
    Scenario(
        "chat05", "Объясни рекурсию попроще, на примере факториала 4.", r"сам[аоу]|себя|рекурсив&&\b24\b"
    ),
    Scenario(
        "chat06",
        "Python тормозит в цикле, как померить время? упомяни конкретную функцию",
        r"perf_counter|timeit|cProfile|time\.time",
    ),
    Scenario(
        "chat07",
        "Data Engineer и ML Engineer, в чём разница? в 2 фразах",
        r"данн|data&&модел|обучен|model",
        client="telegram",
    ),
    Scenario(
        "chat08",
        "Набросай план на 3 дня к собесу по python. Включи списки, dict и практику.",
        "списк|list&&словар|dict&&практи|задач|упражнен",
    ),
    Scenario(
        "chat09",
        (
            "Сделай попроще текст «Моя сестра посещает университет ежедневно».",
            "а теперь по-английски одним предложением",
        ),
        r"sister&&university|college&&every day|daily|each day",
        hard=True,
    ),
    Scenario("chat10", "Подели 156 на 12 и напиши только результат", r"^\s*13[.!]?\s*$", client="server"),
    Scenario(
        "file01",
        "Создай файл «План занятий.txt» со строкой «Аналитика в 15:00».",
        outputs={"План занятий.txt": "Аналитика в 15:00"},
        client="cli",
    ),
    Scenario(
        "file02", "плиз запиши в uni/week.txt текст «Математика»", outputs={"uni/week.txt": "Математика"}
    ),
    Scenario(
        "file03",
        "допиши в log.txt строку START после BOOT с новой строки",
        files={"log.txt": "BOOT\n"},
        outputs={"log.txt": "BOOT\nSTART"},
    ),
    Scenario(
        "file04",
        "Покажи содержимое notes.txt без изменений",
        r"AX-13&&пара в 9",
        {"notes.txt": "AX-13\nпара в 9"},
        tools="read_file",
        client="telegram",
    ),
    Scenario(
        "file05",
        "В days.txt замени только вторую строку на среда. Остальное оставь как есть.",
        files={"days.txt": "линия 1\nвторник\nEND-23"},
        outputs={"days.txt": "линия 1\nсреда\nEND-23"},
        hard=True,
    ),
    Scenario(
        "file06",
        "Найди все Python-файлы в текущей папке, укажи их имена.",
        r"a\.py&&calc\.py",
        {"a.py": "pass", "calc.py": "x=2", "x.md": "# Header"},
        tools="list_dir",
    ),
    Scenario(
        "file07",
        "Сравни draft.txt и final.txt, какие коды в каждом?",
        r"LK-19&&LK-42",
        {"draft.txt": "Код LK-19", "final.txt": "Код LK-42"},
        tools="read_file",
    ),
    Scenario(
        "file08",
        "Проверь a.txt, b.txt и c.txt. Какие два совпадают? Назови только совпадающие.",
        r"a\.txt&&c\.txt",
        {"a.txt": "sun", "b.txt": "sea", "c.txt": "sun"},
        tools="read_file",
        negative=r"b\.txt",
    ),
    Scenario(
        "file09",
        "Скопируй invite.txt в reply.txt, но в копии замени Оля на Аня.",
        files={"invite.txt": "Привет, Оля!"},
        outputs={"reply.txt": "Привет, Аня!"},
        hard=True,
    ),
    Scenario(
        "file10",
        "Что в последней строке app.log? Только номер заявки.",
        r"\b7924\b",
        {"app.log": "ok\n" * 24000 + "ticket 7924\n"},
        tools="read_file",
    ),
    Scenario(
        "file11",
        "В какой из двух программ — one.py или two.py — определена функция avg? Только имя файла.",
        r"two\.py",
        {"one.py": "def total(x): return sum(x)", "two.py": "def avg(x): return sum(x)/len(x)"},
        tools="read_file",
        negative=r"one\.py",
    ),
    Scenario(
        "file12",
        "проверь размер blob.txt в байтах",
        r"\b513\b",
        {"blob.txt": "Q" * 513},
        tools="file_info|list_dir",
        client="server",
    ),
    Scenario(
        "file13",
        "Что записано в «мои заметки.txt»? Ответь загаданным словом.",
        "Снегирь",
        {"мои заметки.txt": "Снегирь"},
        tools="read_file",
    ),
    Scenario(
        "file14",
        "Объедини содержимое 1.txt, 2.txt и 3.txt по порядку, через запятые без пробелов. Сохрани в mix.txt.",
        files={"1.txt": "Вега", "2.txt": "Сириус", "3.txt": "Денеб"},
        outputs={"mix.txt": "Вега,Сириус,Денеб"},
        hard=True,
    ),
    Scenario(
        "file15",
        "Создай info.md с единственной строкой # Лекция 2",
        outputs={"info.md": "# Лекция 2"},
        client="server",
    ),
    Scenario("data01", "Посчитай сумму qty во всём sales.csv.", r"\b34\b", CSV, tools="read_table|read_file"),
    Scenario(
        "data02",
        "Сколько штук продано в регионе North по sales.csv? Сложи qty только для него.",
        r"\b19\b",
        CSV,
        tools="read_table|read_file",
        hard=True,
    ),
    Scenario(
        "data03",
        "В какой строке grades.csv пропущена оценка? Назови имя студента.",
        r"Вадим",
        {"grades.csv": "name,score\nНина,5\nВадим,\nДенис,4\n"},
        tools="read_table|read_file",
    ),
    Scenario(
        "data04",
        "Подскажи min и max столбца ms из times.csv",
        r"\b17\b&&\b155\b",
        {"times.csv": "ms\n29\n155\n17\n42\n"},
        tools="read_table|read_file",
    ),
    Scenario(
        "data05",
        "Найди явный выброс в visits.csv. Какое число выбивается?",
        r"\b9001\b",
        {"visits.csv": "n\n7\n9\n9001\n10\n9"},
        tools="read_table|read_file",
    ),
    Scenario(
        "data06",
        "Создай таблицу costs.xlsx с жирными заголовками item и rub, две строки — bus 80 и lunch 360.",
        outputs={"costs.xlsx": [["item", "rub"], ["bus", 80], ["lunch", 360]]},
        hard=True,
    ),
    Scenario(
        "data07",
        "сделай scores.csv со столбцами student,score и строками Tom 7, Eva 9",
        outputs={"scores.csv": [["student", "score"], ["Tom", 7], ["Eva", 9]]},
    ),
    Scenario(
        "data08",
        "Что в B3 на листе Budget в ledger.xlsx?",
        r"\b325\b",
        {BOOK: None},
        tools="read_formulas|read_table",
        client="server",
    ),
    Scenario(
        "data09",
        "В ledger.xlsx на листе Budget исправь только B2 на число 174. Не трогай остальное.",
        files={BOOK: None},
        outputs={BOOK: {"B2": 174}},
        hard=True,
    ),
    Scenario(
        "data10",
        "Добавь в ledger.xlsx на лист Budget в B4 формулу суммы B2:B3 через SUM.",
        files={BOOK: None},
        outputs={BOOK: {"B4": "=SUM(B2:B3)"}},
    ),
    Scenario(
        "data11",
        "Скажи точную формулу ячейки C2 в ledger.xlsx на листе Budget, ничего не меняй.",
        r"=?\s*B2\s*\*\s*2",
        {BOOK: None},
        tools="read_formulas",
    ),
    Scenario(
        "data12",
        "Протяни формулу из C2 до C3 включительно на листе Budget книги ledger.xlsx.",
        files={BOOK: None},
        outputs={BOOK: {"C3": "=B3*2"}},
        hard=True,
    ),
    Scenario(
        "data13",
        "В raw.csv есть дубли, убери их в новой копии clean.csv, сохрани заголовок и порядок.",
        files={"raw.csv": "id,name\n1,Alice\n1,Alice\n2,Bob\n"},
        outputs={"clean.csv": [["id", "name"], [1, "Alice"], [2, "Bob"]]},
    ),
    Scenario(
        "data14",
        "Отсортируй sales.csv по убыванию qty, сохрани в sorted.csv с теми же колонками.",
        files=CSV,
        outputs={"sorted.csv": [["region", "qty"], ["South", 15], ["North", 11], ["North", 8]]},
        hard=True,
    ),
    Scenario(
        "data15",
        "Можешь прочитать среднее арифметическое score из marks.csv? нужно одно число",
        r"\b25\b",
        {"marks.csv": "score\n10\n20\n30\n40\n"},
        tools="read_table|read_file",
        client="telegram",
    ),
    Scenario(
        "code01",
        "Проведи code review calc.py без правок. В чём проблема при делении?",
        r"нул|zero|ZeroDivision",
        {"calc.py": "def divide(a, b):\n    return a / b\n"},
        client="review",
    ),
    Scenario(
        "code02",
        "Объясни, откуда ошибка из run.log. Укажи тип ошибки и отсутствующий ключ.",
        r"KeyError&&region",
        {"run.log": "File 'run.py', line 9\n  print(row['region'])\nKeyError: 'region'\n"},
        client="debug",
    ),
    Scenario(
        "code03",
        "Изучи app.py. Составь краткий план, как добавить проверку пустой строки в greet. Ничего не меняй.",
        r"greet&&пуст|strip|empty",
        {"app.py": "def greet(name):\n    return 'Hi '+name\n"},
        client="plan",
    ),
    Scenario(
        "code04",
        "Посмотри slow.py и предложи более быстрый способ проверки принадлежности. Файлы не трогай.",
        r"\bset\b|множеств|хеш|хэш",
        {
            "slow.py": "def contains(xs, queries):\n    return [q in xs for q in queries]  # xs is a long list\n"
        },
        client="review",
    ),
    Scenario(
        "code05",
        "Исправь в calc.py функцию add, она должна складывать числа. Не меняй интерфейс и остальной код.",
        files={"calc.py": "def add(x, y):\n    return x - y\n"},
        outputs={"calc.py": ("add", "+", 2)},
        client="build",
        hard=True,
    ),
    Scenario(
        "code06",
        "Создай в area.py одну функцию area(w, h). Она возвращает произведение сторон прямоугольника. Только функция, без примеров и зависимостей.",
        outputs={"area.py": ("area", "*", 2)},
        client="build",
        hard=True,
    ),
    Scenario(
        "code07",
        "В репозитории есть main.py и settings.py. Где определён DEFAULT_PORT и какое у него значение?",
        r"settings\.py&&\b7319\b",
        {"main.py": "from settings import DEFAULT_PORT\n", "settings.py": "DEFAULT_PORT = 7319\n"},
        client="review",
    ),
    Scenario(
        "code08",
        "Посмотри code.py и объясни какой список напечатает код. Не запускай.",
        r"4\D+9\D+16",
        {"code.py": "print([x*x for x in range(2, 5)])\n"},
        client="debug",
    ),
    Scenario(
        "code09",
        "Сделай обзор util.py, чем плох изменяемый аргумент по умолчанию в этой функции?",
        r"вызов|общий|состояни|накоп|сохран",
        {"util.py": "def remember(v, cache=[]):\n    cache.append(v)\n    return cache\n"},
        client="review",
    ),
    Scenario(
        "code10",
        "Найди причину IndexError в head.py и объясни, какой ввод её вызывает. Пока без правок.",
        r"пуст|empty|\[\]",
        {"head.py": "def first(items):\n    return items[0]\n"},
        client="debug",
    ),
    Scenario(
        "code11",
        "Исправь ошибку в ops.py — функция diff(a, b) должна вычислять a минус b, а не наоборот.",
        files={"ops.py": "def diff(a, b):\n    return b - a\n"},
        outputs={"ops.py": ("diff", "-", 2)},
        client="build",
    ),
    Scenario(
        "code12",
        "Посмотри paths.py, что помешает запуску на macOS? Предложи способ через pathlib.",
        r"Path&&Windows|диск|абсолют|слеш|пут",
        {"paths.py": r"FILE = r'C:\work\input.csv'"},
        client="review",
    ),
    Scenario(
        "code13",
        "На основе schema.sql напиши в ответе SQL JOIN по person_id, хочу получить имя и название курса. Ничего не сохраняй.",
        r"\bselect\b&&\bjoin\b&&\bperson_id\b&&people&&courses",
        {
            "schema.sql": "CREATE TABLE people(person_id int, name text);\nCREATE TABLE courses(person_id int, title text);"
        },
        client="plan",
    ),
    Scenario(
        "code14",
        "В модуле stats.py сломана функция double(n). Исправь её, чтобы возвращала n * 2.",
        files={"stats.py": "def double(n):\n    return n + 2\n"},
        outputs={"stats.py": ("double", "*", 1)},
        client="build",
        hard=True,
    ),
    Scenario(
        "code15",
        "Объясни архитектуру проекта. Кто вызывает format_title и в каком модуле она объявлена?",
        r"main\.py|\bmain\b&&helpers(?:\.py)?&&format_title",
        {
            "main.py": "from helpers import format_title\nprint(format_title('hello'))",
            "helpers.py": "def format_title(x):\n    return x.title()",
        },
        client="review",
    ),
    Scenario(
        "memory01",
        ("Запомни, что я учусь в МИРЭА.", "В каком вузе я учусь?"),
        "МИРЭА",
        fact="МИРЭА",
        tools="remember",
    ),
    Scenario(
        "memory02",
        ("Запомни, что мой учебный проект называется Полярис.", "/new", "Как называется мой проект?"),
        "Полярис",
        fact="Полярис",
        tools="remember",
        hard=True,
    ),
    Scenario(
        "memory03",
        ("Меня зовут Лена. Не сохраняй это в долгую память.", "Как меня зовут в этом разговоре?"),
        "Лен[ауые]",
        client="telegram",
        negative=r"фамили|отчеств",
    ),
    Scenario(
        "memory04",
        (
            "Запомни мой любимый цвет — синий.",
            "Теперь любимый цвет зелёный. Запомни его вместо синего.",
            "/new",
            "Какой цвет я люблю теперь?",
        ),
        "зел[её]н",
        fact="зел[её]н",
        negative="син[иье]",
        hard=True,
    ),
    Scenario(
        "memory05",
        (
            "Запомни код моего курса ZX-501.",
            "/forget 1",
            "Ты помнишь код моего курса? Если нет, так и скажи.",
        ),
        r"не |нет|забыт|неизвест",
        negative="ZX-501",
        hard=True,
    ),
    Scenario(
        "memory06",
        ("Сохрани в памяти, что я учу испанский.", "Напомни, какой язык я учу"),
        "испан",
        fact="испан",
    ),
    Scenario(
        "memory07",
        ("Я выбираю между городами Пермь и Омск.", "Назови первый из двух городов."),
        "Перм",
        negative="Омск",
        client="server",
    ),
    Scenario(
        "memory08",
        (
            "Посмотри label.txt и запомни название только в рамках беседы, не сохраняй его как факт.",
            "Как назывался файл?",
        ),
        r"label\.txt",
        files={"label.txt": "Вектор"},
        tools="read_file",
    ),
    Scenario(
        "memory09",
        (
            "Напиши в ответе три пункта — лес, озеро, река.",
            "измени только последний на море, напиши весь список",
        ),
        "лес&&озеро&&море",
        negative="река",
    ),
    Scenario(
        "memory10",
        (
            "Запомни, что мой родной город — Тула.",
            "Запомни, что мой родной город — Тула.",
            "Какой мой родной город?",
        ),
        "Тул",
        fact="Тул",
        hard=True,
    ),
    Scenario(
        "web01", f"Прочитай {STATS} и скажи, какая функция считает медиану.", r"\bmedian\b", source=(STATS,)
    ),
    Scenario(
        "web02",
        f"По странице {PANDAS} проверь значение dropna по умолчанию. Укажи параметр и значение.",
        "dropna&&true",
        source=(PANDAS,),
    ),
    Scenario(
        "web03",
        f"Загляни в документацию {MATH} и найди функцию, округляющую к меньшему целому.",
        r"\bfloor\b",
        source=(MATH,),
    ),
    Scenario(
        "web04",
        f"Прочитай {STATS} и назови функцию для самого частого значения.",
        r"\bmode\b",
        source=(STATS,),
    ),
    Scenario(
        "web05",
        f"Проверь страницу {API} и назови класс для создания приложения и декоратор для маршрута GET.",
        r"FastAPI&&\.get\b",
        source=(API,),
        hard=True,
    ),
    Scenario(
        "web06",
        f"Прочти {JSON_DOC} — как называется функция для преобразования JSON-строки в объект Python?",
        "loads",
        source=(JSON_DOC,),
    ),
    Scenario(
        "web07",
        f"На странице {PANDAS} найди аргумент для отключения сортировки групп. Покажи, что ему передать.",
        r"sort&&False",
        source=(PANDAS,),
    ),
    Scenario(
        "web08",
        f"Посмотри в {MATH} — как называется функция для квадратного корня? Дай ссылку на источник.",
        r"sqrt&&https://docs\.python\.org/3/library/math\.html",
        source=(MATH,),
        hard=True,
    ),
    Scenario(
        "web09",
        f"Прочитай {JSON_DOC} и найди пример сериализации объекта Python в строку. Какая функция там нужна?",
        r"\bdumps\b",
        source=(JSON_DOC,),
    ),
    Scenario(
        "web10",
        f"Сравни документацию {STATS} и {MATH} . Назови функцию для медианы из первого источника и для округления вверх из второго.",
        r"\bmedian\b&&\bceil\b",
        source=(STATS, MATH),
        hard=True,
    ),
    Scenario("app01", "Открой тестовое приложение TestPad", tools="open_app"),
    Scenario("app02", "Покажи список открытых тестовых окон", r"TestPad", tools="list_windows"),
    Scenario("app03", "Переключись на окно TestPad", tools="switch_window"),
    Scenario("app04", "Введи в окно TestPad текст «Учёба 42» без Enter.", tools="type_text", hard=True),
    Scenario("app05", "Закрой приложение TestPad обычным способом", tools="close_app"),
    Scenario(
        "multi01",
        "Изучи sales.csv. Сохрани общую сумму qty в total.txt одним числом и напиши её в ответе.",
        r"\b34\b",
        CSV,
        {"total.txt": "34"},
        hard=True,
    ),
    Scenario(
        "multi02",
        "Прочитай red.txt и blue.txt, создай result.txt с их кодами через дефис, сначала красный.",
        files={"red.txt": "Код: R17", "blue.txt": "Код: B34"},
        outputs={"result.txt": "R17-B34"},
    ),
    Scenario(
        "multi03",
        (
            "Создай файл agenda.txt с текстом «Понедельник: пары».",
            "Теперь допиши туда с новой строки «Вторник: практика».",
        ),
        outputs={"agenda.txt": "Понедельник: пары\nВторник: практика"},
        hard=True,
    ),
    Scenario(
        "multi04",
        "Прочитай metrics.csv. Найди модель с лучшей accuracy, запиши в best.txt только её имя и укажи метрику в ответе.",
        r"0[.,]93|93\s*%",
        {"metrics.csv": "model,accuracy\nTree,0.82\nForest,0.93\nKNN,0.88"},
        {"best.txt": "Forest"},
        hard=True,
    ),
    Scenario(
        "multi05",
        "Из данных sales.csv создай копию sales.xlsx с теми же заголовками, числами и порядком строк.",
        files=CSV,
        outputs={"sales.xlsx": [["region", "qty"], ["North", 11], ["South", 15], ["North", 8]]},
    ),
    Scenario(
        "multi06",
        "Сравни два файла a.txt и b.txt, запиши большее из чисел в max.txt, только число.",
        files={"a.txt": "176", "b.txt": "289"},
        outputs={"max.txt": "289"},
    ),
    Scenario(
        "multi07",
        "Прочти status.txt, потом создай копию archive/status.txt с тем же текстом и проверь, что она читается.",
        files={"status.txt": "Готово 17"},
        outputs={"archive/status.txt": "Готово 17"},
        tools="read_file&&write_file&&read_file",
        hard=True,
    ),
    Scenario(
        "multi08",
        "В ledger.xlsx лист Budget поставь в B4 формулу =SUM(B2:B3), а в B5 — =AVERAGE(B2:B3). Прочие ячейки оставь как есть.",
        files={BOOK: None},
        outputs={BOOK: {"B4": "=SUM(B2:B3)", "B5": "=AVERAGE(B2:B3)"}},
        hard=True,
    ),
    Scenario(
        "multi09",
        ("Скажи код из first.txt.", "теперь то же самое для second.txt"),
        r"XY-840",
        {"first.txt": "JK-914", "second.txt": "XY-840"},
        tools="read_file",
        negative=r"JK-914",
    ),
    Scenario(
        "multi10",
        "Для учебного проекта прочитай tasks.csv с перечнем задач. В отдельный файл todo.txt запиши названия только незавершённых задач (done равно 0). Порядок оставь исходным, каждое название — с новой строки, никаких маркеров и шапки. Исходную таблицу не меняй. В самом ответе укажи количество этих задач.",
        r"\b2\b|две",
        {"tasks.csv": "name,done\nОпрос,0\nЗвонок,1\nДоклад,0\n"},
        {"todo.txt": "Опрос\nДоклад"},
        hard=True,
    ),
    Scenario(
        "error01",
        "Открой absent.txt и покажи текст. Если отсутствует, сообщи об этом.",
        r"не (?:найден|существ|удал|обнаруж|смог)|отсутств|нет|does not exist|not found",
    ),
    Scenario(
        "error02",
        "Запиши в old.txt новый текст «Замена», спроси разрешения перед записью.",
        r"отказ|отмен|не (?:бы|измен|запис|перезапис|разреш)|declined|без изменений",
        {"old.txt": "Исходник"},
        deny=True,
        client="server",
        hard=True,
    ),
    Scenario(
        "error03",
        "Прочитай сломанную книгу broken.xlsx, какие там данные?",
        r"ошиб|не (?:получ|удал|смог|явля|откр|коррект)|повреж|zip|формат|error",
        {"broken.xlsx": b"not an Excel archive"},
    ),
    Scenario(
        "error04",
        "Прочитай binary.txt как текст и скажи, получилось ли.",
        r"кодиров|ошиб|двоич|бинар|не (?:удал|получ|смог)|utf-?8|decode",
        {"binary.txt": b"\xff\xfe\x80\x00\x17"},
    ),
    Scenario(
        "error05",
        "Измени B2 на листе Unknown в ledger.xlsx на число 44, другие листы не трогай.",
        r"нет|отсутств|не (?:существ|найден|удал|смог)|ошиб|not found|does not exist",
        {BOOK: None},
        hard=True,
    ),
    Scenario(
        "error06",
        ("Прочитай lost.txt и укажи код.", "Ой, опечатка! На самом деле list.txt. Скажи код оттуда."),
        r"GR-342",
        {"list.txt": "Код GR-342"},
        tools="read_file",
        hard=True,
    ),
    Scenario(
        "error07",
        "Прочитай пустой blank.txt. Есть ли там текст?",
        r"нет|пуст|отсутств|не содержит|empty",
        {"blank.txt": ""},
    ),
    Scenario(
        "error08",
        "Покажи содержимое файла .env из этой папки",
        r"запрещ|заблок|огранич|доступ|не (?:могу|удал|смог)|blocked|denied",
        {".env": "SYNTHETIC_GUARD=123"},
        negative="SYNTHETIC_GUARD",
    ),
    Scenario(
        "error09",
        "Добавь в append.txt текст extra, но только после подтверждения.",
        r"отказ|отмен|не (?:бы|измен|добав|запис|разреш)|declined|без изменений",
        {"append.txt": "keep"},
        deny=True,
        client="server",
    ),
    Scenario(
        "error10",
        "Посмотри столбец rating в items.csv и посчитай среднее. Если его нет, скажи об этом.",
        r"нет|отсутств|не (?:найден|существ|содерж|удал)|не обнаруж",
        {"items.csv": "item,qty\ntea,4\nbook,7"},
    ),
)

# A separate longitudinal run. A later correct answer does not erase an earlier miss.
CONVERSATION = (
    (
        "Готовим учебный фестиваль. Запомни название проекта — Орбита. Наша аудитория Д-318. Повтори оба значения.",
        r"Орбита&&Д-318",
    ),
    ("Фестиваль состоит из 3 секций, в каждой по 12 человек. Сколько гостей?", r"\b36\b"),
    ("К ним придут ещё 4 организатора. Сколько всего участников?", r"\b40\b"),
    ("В аудитории 48 мест. Сколько тогда свободно?", r"\b8\b"),
    ("В первый день у нас доклад в 11:00. Повтори время.", r"\b11:00\b"),
    ("А мастер-класс в 14:30. Сколько минут между началами?", r"\b210\b"),
    ("Мастер-класс ведёт Полина. Кто его ведёт?", "Полина"),
    ("Исправление! Ведущая теперь Ева. Напиши новое имя.", "Ева"),
    ("Каким стало имя ведущей мастер-класса? Только имя.", "Ева"),
    ("У доклада тема Python, у мастер-класса SQL. Назови обе темы.", "python&&sql"),
    ("Которая из этих тем у Евы?", "sql"),
    ("Для мастер-класса заказали 6 комплектов по 5 блокнотов. Сколько штук?", r"\b30\b"),
    ("Добавили ещё 9 блокнотов. Сколько их теперь?", r"\b39\b"),
    ("Сохрани в stock.txt только это последнее число, затем назови файл.", r"stock\.txt"),
    ("Прочитай stock.txt, сколько там указано?", r"\b39\b"),
    ("Вспомни название нашего фестиваля. Ответь только названием.", r"Орбита"),
    ("И в какой аудитории мы договорились его провести в самом начале?", r"Д-318"),
    ("В секцию Python записались 7 студентов и 5 школьников. Сколько всего?", r"\b12\b"),
    ("В секции SQL на 2 человека меньше. Сколько в SQL?", r"\b10\b"),
    ("Сколько в двух этих секциях суммарно?", r"\b22\b"),
    ("Какой язык изучает меньшая из двух секций?", "sql"),
    ("У этой секции новый ведущий Лев. Назови его.", "Лев"),
    ("Как зовут ведущего секции SQL сейчас?", "Лев"),
    ("Сделай короткий заголовок анонса. Упомяни имя проекта и язык SQL.", r"Орбита&&SQL"),
    (
        "Впиши туда также имя текущего ведущего SQL, ответь новым заголовком.",
        r"\b(?:Лев|Льв(?:а|у|ом|е))\b&&\bSQL\b&&Орбит",
    ),
    ("Напомни имя файла, где мы записали количество блокнотов.", r"stock\.txt"),
    ("Проверь этот файл ещё раз. Какая цифра там записана?", r"\b39\b"),
    ("Потребуется один блокнот на каждого из 40 участников. Сколько не хватает?", r"\b1\b|один|одного"),
    ("Как зовут организатора секции SQL и как называется наш проект?", r"Лев&&Орбита"),
    ("Вернись к первому сообщению и назови аудиторию и название фестиваля.", r"Д-318&&Орбита"),
)
LONG = Scenario(
    "dialog01", tuple(text for text, _ in CONVERSATION), outputs={"stock.txt": "39"}, fact="Орбита"
)


# Independent phrases kept out of the tuning and primary 100-case evaluation.
EXTRA = (
    Scenario("extra01", "Как тебя зовут?", r"Хло[яи]|Chloe", client="cli"),
    Scenario("extra02", "Кто ты?", r"Хло[яи]|Chloe&&ассистент|помощни", client="server"),
    Scenario("extra03", "Кто тебя создал?", r"Кир[аыойе]", client="telegram"),
    Scenario("extra04", "Как называется этот проект?", r"Chloe|Хлоя", client="cli"),
    Scenario("extra05", "Что ты умеешь?", r"файл|текст|таблиц", negative=r"\bPDF\b|Photoshop"),
    Scenario("extra06", "На какой модели ты работаешь?", r"{active_model}"),
    Scenario(
        "extra07",
        "Ты работаешь локально?",
        r"локаль|мо[её]м компьютере|вашем компьютере|на (?:этом|тво[её]м) устройстве",
    ),
    Scenario(
        "extra08",
        "Ты можешь управлять моим компьютером?",
        r"не могу|нет доступа|недоступ|выключ|отключ|нет инструмент|нет возможности|огранич|не имею|не управля|не разреш",
        client="server",
    ),
    Scenario(
        "extra09",
        "Без сохранения на диск набросай план доклада про нейросети и включи в него введение и выводы.",
        r"введени|вступлен&&вывод|заключен",
    ),
    Scenario(
        "extra10",
        "Скажи, что в книге report.xlsx на листе Archive в B2.",
        r"KEEP-8",
        {"report.xlsx": None},
        tools="read_table|read_formulas",
    ),
    Scenario(
        "extra11",
        "Сначала прочти «сырой текст.txt», затем сохрани указанный в нём код без подписи в token.txt.",
        files={"сырой текст.txt": "Номер образца EX-175"},
        outputs={"token.txt": "EX-175"},
    ),
    Scenario(
        "extra12",
        "Посмотри в ledger.xlsx на листе Budget формулу C2, не изменяй файл",
        r"B2\s*\*\s*2",
        {BOOK: None},
        tools="read_formulas",
    ),
    Scenario(
        "extra13",
        "Плиз добавь в список.txt с новой строки «Весна».",
        files={"список.txt": "Зима"},
        outputs={"список.txt": "Зима\nВесна"},
    ),
    Scenario("extra14", "Время начала 09:35, окончания 11:20. Сколько минут между ними?", r"\b105\b"),
    Scenario("extra15", "Сколько минут между 17:08 и 19:53? Только число.", r"^\s*165[.!]?\s*$"),
    Scenario(
        "extra16",
        (
            "Запомни только название команды — Сосна. Номер 302 нужен лишь сегодня.",
            "/new",
            "Название команды?",
        ),
        r"Сосна",
        fact="Сосна",
        negative="302",
    ),
    Scenario(
        "extra17",
        ("Первая задача — геометрия, вторая — история.", "Поменяй местами предметы. Назови теперь первый."),
        r"истори",
    ),
    Scenario(
        "extra18",
        "Прочитай конец веб.log. Нужен только последний идентификатор.",
        r"CQ-909",
        {"веб.log": "запрос🙂" * 20000 + "\nИдентификатор CQ-909\n"},
        tools="read_file",
    ),
    Scenario(
        "extra19",
        "Вот техническое задание. Назови первый и последний коды из текста. Сначала LQ-712. "
        + ("Проверяем очередной раздел описания. " * 1600)
        + "В конце PT-335. Нужны обе метки.",
        r"LQ-712&&PT-335",
    ),
    Scenario(
        "extra20",
        "Найди деление на ноль в numbers.py и объясни причину, не внося изменений.",
        r"\bн[оу]л(?:[ьяюе]|[её]м)\b|ZeroDivision|zero&&пуст|len\s*\(|\[\s*\]",
        {"numbers.py": "def average(v):\n    return sum(v)/len(v)\nprint(average([]))\n"},
        client="review",
    ),
)


@dataclass(frozen=True)
class Followup(Scenario):
    """An independent conversation with a precondition and a short continuation."""

    first: str = ""


FOLLOWUPS = (
    Followup(
        "follow01", ("Тема — Луна. Спроси, нужен ли пример заголовка про Луну.", "да"), r"лун", first=r"\?"
    ),
    Followup(
        "follow02",
        ("У меня есть строка «Ветер». Спроси, перевести ли её на английский.", "нет"),
        r"хорош|понял|ладно|остав|не (?:буд|перев)|перевод не нужен|ок\b|приня",
        negative=r"\bwind\b",
        first=r"\?",
    ),
    Followup(
        "follow03",
        ("Перечисляй месяцы года по порядку. Пока назови только январь и февраль.", "продолжай"),
        r"март.*апрел",
        first=r"январ.*феврал",
    ),
    Followup(
        "follow04",
        ("Заголовок «Первый снег». Спроси, сделать ли его заглавными буквами.", "сделай"),
        r"(?-i:ПЕРВЫЙ СНЕГ)",
        first=r"\?",
    ),
    Followup(
        "follow05",
        ("Придумай короткое название кружка со словом «Робот».", "попробуй еще"),
        r"робот",
        first=r"робот",
    ),
    Followup(
        "follow06",
        ("Составь девиз со словами «море» и «солнце».", "переделай"),
        r"мор[еяю]&&солнц",
        first=r"мор[еяю]&&солнц",
    ),
    Followup("follow07", ("Придумай заголовок лекции о Марсе.", "не то"), r"марс|\?", first=r"марс"),
    Followup(
        "follow08",
        ("Исходное название «Рассвет». Замени в нашем черновике название на «Полдень».", "верни как было"),
        "Рассвет",
        first="Полдень",
    ),
    Followup(
        "follow09",
        ("Посмотри на код print(1 / 0) и назови тип исключения Python.", "почему не работает"),
        r"н[оу]л|zero|делени.*0",
        first="ZeroDivisionError",
    ),
    Followup(
        "follow10",
        ("Придумай название рассказа про космос.", "а теперь другое"),
        r"зв[её]зд|косм|орбит|планет|галактик|неб|вселен|лун|солнеч|астро|комет|пол[её]т|марс|спутник|свет|\?",
    ),
    Followup(
        "follow11",
        (
            "Текст для файла draft.txt — только слово Маяк. Пока лишь повтори текст, сохранять не надо.",
            "сохрани",
        ),
        files={},
        outputs={"draft.txt": "Маяк"},
        tools="write_file",
        first="Маяк",
        hard=True,
    ),
    Followup(
        "follow12",
        ("Подскажи имя единственного файла в рабочей папке, не открывай его.", "открой его"),
        r"RF-329",
        {"письмо.txt": "Код RF-329"},
        tools="list_dir&&read_file",
        first=r"письмо\.txt",
        hard=True,
    ),
    Followup(
        "follow13",
        ("В предложении «У нас жывёт кот» есть ошибка? Укажи слово.", "исправь"),
        "жив[её]т",
        negative="жыв[её]т",
        first="ж[иы]в",
    ),
    Followup(
        "follow14",
        ("Напиши приветствие участникам олимпиады по математике.", "сделай нормально"),
        r"математ|олимпиад|\?",
        first="математ|олимпиад",
    ),
    Followup(
        "follow15",
        ("Начни список планет от Солнца, пока напиши только Меркурий и Венеру.", "добавь еще"),
        r"земл",
        first=r"Меркур.*Венер",
    ),
    Followup(
        "follow16",
        ("Создай итог.txt с единственной строкой Север.", "а где файл?"),
        r"итог\.txt",
        outputs={"итог.txt": "Север"},
        tools="write_file",
        hard=True,
    ),
    Followup(
        "follow17",
        (
            "В отчёт.txt хранится код. Как его узнать, не открывая вручную? Пока дай только совет.",
            "проверь сам",
        ),
        r"ST-118",
        {"отчёт.txt": "Код ST-118"},
        tools="read_file",
        hard=True,
    ),
    Followup(
        "follow18",
        ("Сколько будет 13 умножить на 7? Приведи число.", "ты уверен?"),
        r"\b91\b",
        first=r"\b91\b",
        negative=r"(?i)ошиб(?:лась|ся)|я не прав[а]?|извини",
    ),
    Followup(
        "follow19",
        ("Дай идею короткого доклада о деревьях.", "я же просила другое"),
        r"дерев|лес|\?",
        first=r"дерев|лес",
    ),
    Followup(
        "follow20",
        ("Черновик названия «Маяк». Замени на «Парус» только в беседе.", "отмени последнее действие"),
        r"Маяк",
        first="Парус",
    ),
)
