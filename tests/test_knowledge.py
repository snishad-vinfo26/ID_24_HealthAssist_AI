from __future__ import annotations

import unittest
from pathlib import Path

from healthassist.knowledge import load_knowledge_base


class KnowledgeLoadingTests(unittest.TestCase):
    def test_pdf_documents_are_loaded_and_chunked(self) -> None:
        data_dir = Path(__file__).resolve().parents[1] / "data"
        documents = load_knowledge_base(data_dir=data_dir)

        self.assertTrue(documents)
        self.assertTrue(any("sample pdf" in doc.content.lower() for doc in documents))
        self.assertTrue(any(doc.title.lower().startswith("sample") for doc in documents))


if __name__ == "__main__":
    unittest.main()
