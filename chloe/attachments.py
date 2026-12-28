"""Safe handling of files received from Telegram."""
import uuid
from pathlib import Path, PurePosixPath


def safe_attachment_path(filename: str, inbox: Path) -> Path:
    """
    Build a safe destination for a Telegram attachment.

    - Removes directory components from the supplied filename.
    - Prevents path traversal.
    - Keeps files inside inbox.
    - Avoids overwriting existing files.
    """
    inbox = inbox.resolve()
    inbox.mkdir(parents=True, exist_ok=True)

    # Telegram filenames may contain either Unix or Windows separators.
    normalized = (filename or "file").replace("\\", "/")
    clean_name = PurePosixPath(normalized).name

    if clean_name in ("", ".", ".."):
        clean_name = "file"

    # Avoid hidden (dot-prefixed) or excessively long names.
    clean_name = clean_name.lstrip(".")[:180] or "file"

    suffix = Path(clean_name).suffix[:20]
    stem = Path(clean_name).stem[:100] or "file"

    # A random name prevents accidental overwrites.
    for _ in range(10):
        unique_name = f"{stem}_{uuid.uuid4().hex[:8]}{suffix}"
        destination = (inbox / unique_name).resolve()

        if destination.parent != inbox:
            raise PermissionError("Attachment path is outside inbox.")

        if not destination.exists():
            return destination

    raise FileExistsError("Could not allocate a unique attachment filename.")
