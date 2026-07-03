from __future__ import annotations

import json
import re
from pathlib import Path

from healthassist.models import KnowledgeDocument


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_knowledge_base(data_dir: Path | None = None) -> list[KnowledgeDocument]:
    base_dir = data_dir or DATA_DIR
    documents: list[KnowledgeDocument] = []
    knowledge_file = base_dir / "knowledge_base.json"
    if knowledge_file.exists():
        data = json.loads(knowledge_file.read_text(encoding="utf-8"))
        documents.extend(KnowledgeDocument(**item) for item in data)
    documents.extend(load_pdf_documents(base_dir))
    return documents


def load_pdf_documents(data_dir: Path) -> list[KnowledgeDocument]:
    documents: list[KnowledgeDocument] = []
    pdf_paths = sorted(data_dir.glob("*.pdf"))
    for pdf_path in pdf_paths:
        text = extract_pdf_text(pdf_path)
        if not text:
            continue
        for index, chunk in enumerate(chunk_text(text), start=1):
            documents.append(
                KnowledgeDocument(
                    id=f"{pdf_path.stem}-{index:02d}",
                    title=f"{pdf_path.stem.replace('_', ' ').title()} (chunk {index})",
                    category="pdf-reference",
                    content=chunk,
                )
            )
    return documents


def extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return _normalize_whitespace("\n".join(pages))


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 120) -> list[str]:
    normalized = _normalize_whitespace(text)
    if not normalized:
        return []

    words = normalized.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(start + chunk_size - overlap, start + 1)
    return chunks


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_medication_cautions() -> dict[str, list[str]]:
    return json.loads((DATA_DIR / "medication_cautions.json").read_text(encoding="utf-8"))
