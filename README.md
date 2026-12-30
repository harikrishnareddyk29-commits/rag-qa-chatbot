# Grounded document QA

A small, runnable document question-answering project. It demonstrates ingestion, overlapping text chunks, BM25 retrieval, evidence citations and an optional LLM generation adapter. The offline baseline takes no API key and sends no documents to a remote service.

## Run locally

Requires Python 3.10+; no Python dependencies for the default mode.

```bash
git clone https://github.com/harikrishnareddyk29-commits/rag-qa-chatbot.git
cd rag-qa-chatbot
python rag.py --docs examples "How are refunds issued?"
python -m unittest discover -s tests -v
python evaluate.py
```

The CLI reports an extracted answer, numbered sources with document names and chunk numbers, and retrieval scores. Unmatched queries return a no-evidence message instead of inventing an answer.

## Architecture

```mermaid
flowchart LR
  D[Text and Markdown] --> C[Overlapping chunks]
  C --> I[BM25 index]
  Q[Question] --> I
  I --> E[Ranked evidence]
  E --> A[Extractive baseline]
  E --> G[Optional LLM adapter]
  A --> R[Answer and sources]
  G --> R
```

## Optional generation

Supply the full chat-completions URL of an OpenAI-compatible endpoint you trust, along with its model name. For example, if you already run a compatible model server locally:

```bash
python rag.py --docs examples --endpoint http://localhost:8080/v1/chat/completions --model YOUR_MODEL "What is the refund policy?"
```

An authenticated endpoint can use the optional `RAG_API_KEY` environment variable. Using this mode intentionally shares the question and retrieved text with that server; pricing and privacy depend on the provider. Do not use confidential documents with an untrusted endpoint. No remote server is required or called by default. The adapter is covered by mocked tests; a real-model integration is not yet verified.

## Evaluation

`python evaluate.py` reports top-1 retrieval recall and measured query time on four synthetic policy questions. This is a reproducible smoke benchmark, not an assessment of enterprise accuracy. Unit tests cover retrieval, citations, chunking, ingestion, validation and the generation adapter.

## Scope and next steps

Implemented: local text and Markdown ingestion, BM25 ranking, extractive answering, citation metadata and opt-in generation. The default baseline is not an LLM. Retrieval is lexical rather than semantic; overlap is not proof that a question is answerable. Generated claims and citations are not independently verified.

Potential extensions: semantic embeddings, vector database, PDF ingestion, reranking, API and multi-document faithfulness evaluation. These are not implemented in the current release.

MIT license.
