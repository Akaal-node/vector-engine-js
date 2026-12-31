"""Offline tests for EmbeddingService, LLMService, and RAG pipeline.

All Ollama HTTP calls are mocked using ``httpx.MockTransport`` and verified
against the exact request/response contracts from the original JavaScript
``embeddingService.js`` and ``llmService.js``.
"""

import json

import httpx
import pytest

from src.core.index_manager import VectorIndexManager
from src.services.embedding_service import EmbeddingService
from src.services.llm_service import LLMService
from src.services.rag_service import ask_documents
from src.services.vector_search_service import insert_text


def _mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_embedding_service_contract_prefixes_and_caching():
    captured_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={"embedding": [1.0, 0.0, 0.5]})

    service = EmbeddingService(client=_mock_client(handler))
    v1 = service.embed_document("hello world")
    v2 = service.embed_document("hello world")
    v3 = service.embed_query("hello world")

    assert v1 == v2 == v3 == [1.0, 0.0, 0.5]
    assert len(captured_requests) == 2

    doc_req, query_req = captured_requests
    assert doc_req.method == "POST"
    assert str(doc_req.url) == "http://localhost:11434/api/embeddings"
    assert doc_req.headers["content-type"] == "application/json"

    assert json.loads(doc_req.content) == {
        "model": "nomic-embed-text:latest",
        "prompt": "search_document: hello world",
    }
    assert json.loads(query_req.content) == {
        "model": "nomic-embed-text:latest",
        "prompt": "search_query: hello world",
    }


def test_embedding_service_dimension_mismatch():
    responses = iter([[1.0, 2.0], [1.0, 2.0, 3.0]])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": next(responses)})

    service = EmbeddingService(client=_mock_client(handler))
    service.embed_document("first")
    with pytest.raises(ValueError, match="dimension mismatch"):
        service.embed_document("second")


def test_embedding_service_invalid_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": []})

    service = EmbeddingService(client=_mock_client(handler))
    with pytest.raises(ValueError, match="Invalid embedding received from Ollama"):
        service.embed_document("bad")


def test_embedding_service_connection_and_missing_model_errors():
    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    service = EmbeddingService(client=_mock_client(connect_fail))
    with pytest.raises(ConnectionError, match="ollama pull nomic-embed-text:latest"):
        service.embed_query("test")

    def not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    service_404 = EmbeddingService(client=_mock_client(not_found))
    with pytest.raises(RuntimeError, match="ollama pull nomic-embed-text:latest"):
        service_404.embed_document("test")


def test_llm_service_contract_and_prompt_template():
    captured_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={"response": "  Grounded answer.  "})

    service = LLMService(client=_mock_client(handler))
    answer = service.generate_answer(
        "What is HNSW?",
        [{"metadata": {"text": "HNSW is a graph-based ANN index."}}],
    )

    assert answer == "Grounded answer."
    assert len(captured_requests) == 1

    req = captured_requests[0]
    assert req.method == "POST"
    assert str(req.url) == "http://localhost:11434/api/generate"
    assert req.headers["content-type"] == "application/json"

    body = json.loads(req.content)
    assert body["model"] == "qwen3.5:2b-q4_K_M"
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0.2}
    assert "DOCUMENTS:\nDocument 1:\nHNSW is a graph-based ANN index." in body["prompt"]
    assert "USER QUESTION:\nWhat is HNSW?" in body["prompt"]
    assert "using only the information" in body["prompt"]


def test_llm_service_empty_docs_and_error_handling():
    service = LLMService()
    assert (
        service.generate_answer("Anything?", [])
        == "I could not find relevant information to answer your question."
    )

    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    offline_service = LLMService(client=_mock_client(connect_fail))
    with pytest.raises(ConnectionError, match="ollama pull qwen3.5:2b-q4_K_M"):
        offline_service.generate_answer("Q?", [{"metadata": {"text": "ctx"}}])

    def not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    missing_model_service = LLMService(client=_mock_client(not_found))
    with pytest.raises(RuntimeError, match="ollama pull qwen3.5:2b-q4_K_M"):
        missing_model_service.generate_answer("Q?", [{"metadata": {"text": "ctx"}}])

    def bad_payload(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": 123})

    bad_service = LLMService(client=_mock_client(bad_payload))
    with pytest.raises(ValueError, match="Invalid response from Ollama"):
        bad_service.generate_answer("Q?", [{"metadata": {"text": "ctx"}}])


def test_rag_pipeline_end_to_end_mocked():
    def embed_handler(request: httpx.Request) -> httpx.Response:
        text = request.read().decode("utf-8").lower()
        if "python" in text:
            vec = [1.0, 0.0, 0.0]
        elif "graph" in text:
            vec = [0.0, 1.0, 0.0]
        else:
            vec = [0.0, 0.0, 1.0]
        return httpx.Response(200, json={"embedding": vec})

    def llm_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "Python is great for AI."})

    emb_service = EmbeddingService(client=_mock_client(embed_handler))
    llm_service = LLMService(client=_mock_client(llm_handler))

    index = VectorIndexManager(algorithm="bruteForce", options={"metric": "cosine"})
    insert_text(
        index,
        "doc-1",
        "Python is widely used for AI.",
        metadata={"documentId": "docA", "chunkNumber": 1, "source": "a.pdf"},
        embedding_service=emb_service,
    )
    insert_text(
        index,
        "doc-2",
        "Graph algorithms navigate edges.",
        metadata={"documentId": "docB", "chunkNumber": 1, "source": "b.pdf"},
        embedding_service=emb_service,
    )

    result = ask_documents(
        index,
        "What about Python?",
        k=1,
        embedding_service=emb_service,
        llm_service=llm_service,
    )
    assert result["answer"] == "Python is great for AI."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["documentId"] == "docA"
    assert result["sources"][0]["chunkNumber"] == 1
