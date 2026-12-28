"""The loopback server and local clients share an operator-only credential."""

import os
import secrets
import stat

from .. import config


def validate_token(token):
    if (
        not isinstance(token, str)
        or not 32 <= len(token) <= 4096
        or not token.isascii()
        or not token.isprintable()
        or " " in token
    ):
        raise ValueError(
            "CHLOE_API_TOKEN должен содержать от 32 до 4096 печатных ASCII-символов без пробелов."
        )
    return token


def credential(*, create=False):
    if "CHLOE_API_TOKEN" in os.environ:
        return validate_token(os.environ["CHLOE_API_TOKEN"])
    path = config.HOME / "platform.token"
    if create:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w", encoding="ascii") as output:
                output.write(secrets.token_urlsafe(32))
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(
            "Токен локального сервера ещё не создан. Для обычного чата запустите python -m chloe "
            "или python -m chloe --api. Для фоновых заданий сначала запустите python -m chloe serve "
            "в отдельном терминале с тем же CHLOE_HOME."
        ) from exc
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or (os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077))
    ):
        raise PermissionError(f"Проверьте права файла {path}. Доступ нужен только владельцу.")
    return validate_token(path.read_text("ascii").strip())
