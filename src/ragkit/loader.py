"""Load documents from a directory (.md, .txt, and .pdf if pypdf is installed)."""

from __future__ import annotations

from pathlib import Path


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("PDF support needs `pip install pypdf`") from e
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_directory(directory: str | Path) -> dict[str, str]:
    """Return {filename: text} for every supported file in the directory."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")
    docs: dict[str, str] = {}
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() in {".md", ".txt", ".pdf"}:
            text = read_file(p).strip()
            if text:
                docs[p.name] = text
    return docs
