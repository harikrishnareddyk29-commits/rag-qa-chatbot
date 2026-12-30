import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from rag import Chunk, Retriever, answer, chunk_text, generate, load_documents


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.index = Retriever([
            Chunk("policy.md", 1, "Refunds are issued within 30 days."),
            Chunk("shipping.md", 1, "Standard shipping takes five days."),
        ])

    def test_retrieval_and_citation(self):
        result = answer(self.index, "When are refunds issued?")
        self.assertIn("30 days", result["answer"])
        self.assertIn("[1]", result["answer"])
        self.assertEqual("policy.md", result["sources"][0]["source"])

    def test_no_evidence(self):
        self.assertEqual([], answer(self.index, "volcano")["sources"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            answer(self.index, " ")
        with self.assertRaises(ValueError):
            self.index.search("refunds", 0)
        with self.assertRaises(ValueError):
            chunk_text("x", "hello", 5, 5)

    def test_overlap(self):
        chunks = chunk_text("x", "one two three four five six seven", 4, 1)
        self.assertEqual(["one two three four", "four five six seven"], [c.text for c in chunks])

    def test_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.txt").write_text("sample text", encoding="utf-8")
            (root / "ignore.csv").write_text("ignored", encoding="utf-8")
            self.assertEqual(["sample.txt"], [c.source for c in load_documents(root)])

    @patch("rag.urllib.request.urlopen")
    def test_optional_generation_adapter(self, mocked):
        mocked.return_value = io.BytesIO(json.dumps({"choices": [{"message": {"content": "Thirty days [1]."}}]}).encode())
        result = generate(answer(self.index, "refunds"), "refunds", "http://localhost:8080/v1/chat/completions", "demo")
        self.assertEqual("generated", result["mode"])
        self.assertEqual("Thirty days [1].", result["answer"])
        self.assertIn(b"untrusted data", mocked.call_args.args[0].data)

    @patch("rag.urllib.request.urlopen")
    def test_no_evidence_skips_model(self, mocked):
        result = generate(answer(self.index, "volcano"), "volcano", "http://localhost:8080/v1/chat/completions", "demo")
        self.assertEqual("extractive", result["mode"])
        mocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
