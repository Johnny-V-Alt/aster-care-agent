"""Offline tests of retrieval boundaries and the real HTTP provider protocol.

All HTTP traffic is routed to httpx.MockTransport; no credentials or network
services are required. These cases do not tune retrieval on the regression set.
"""
import json
from types import SimpleNamespace

import httpx
import pytest

from app.provider import Provider
from app.retrieval import Retriever


def document(doc_id="A", title="Network setup", text="Connect the gateway to 2.4GHz WiFi", active=True):
    return {"id": doc_id, "title": title, "text": text, "category": "network",
            "source": f"fixture://test/{doc_id}", "version": 1, "active": active}


def intercept_http(monkeypatch, handler):
    real_client = httpx.Client
    transport = httpx.MockTransport(handler)

    def factory(**kwargs):
        return real_client(transport=transport, **kwargs)

    # Both modules import the same httpx module. Preserve the real constructor
    # before monkeypatching and ensure every call uses the in-memory transport.
    monkeypatch.setattr(httpx, "Client", factory)


def remote_config():
    return {"base_url": "https://embedding.invalid/v1", "api_key": "test-only", "model": "fake-embedding"}


def provider_settings(configured=True):
    return SimpleNamespace(llm_configured=configured, llm_base_url="https://model.invalid/v1",
                           llm_api_key="test-only", llm_model="fake-model")


def test_local_retrieval_active_filter_and_reindex_isolation():
    first = document("old", "Network", "WiFi connection setup")
    hidden = document("hidden", "Private", "WiFi connection setup", False)
    retriever = Retriever([first, hidden])
    assert [hit["id"] for hit in retriever.search("WiFi")] == ["old"]
    retriever.replace_documents([document("new", "Power", "Power adapter cable light")])
    assert {hit["id"] for hit in retriever.search("Power")} == {"new"}
    assert retriever.search("WiFi") == []
    retriever.replace_documents([])
    assert retriever.search("Power") == []


def test_two_retrievers_do_not_share_corpus_or_remote_cache(monkeypatch):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body["input"])
        return httpx.Response(200, json={"data": [
            {"index": i, "embedding": [1.0, 0.25, 0.5]}
            for i in range(len(body["input"]))
        ]})

    intercept_http(monkeypatch, handler)
    left = Retriever([document("left", text="WiFi setup")], remote_config())
    right = Retriever([document("right", text="WiFi setup")], remote_config())
    assert [h["id"] for h in left.search("WiFi")] == ["left"]
    assert [h["id"] for h in right.search("WiFi")] == ["right"]
    # Query caches are instance-scoped: both send their first identical query.
    assert sum(inputs == ["WiFi"] for inputs in requests) == 2
    left.replace_documents([document("replacement", text="WiFi updated settings")])
    assert [h["id"] for h in left.search("WiFi")] == ["replacement"]
    assert [h["id"] for h in right.search("WiFi")] == ["right"]


def test_remote_embedding_protocol_and_success_metadata(monkeypatch):
    calls = []

    def handler(request):
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer test-only"
        payload = json.loads(request.content)
        assert payload["model"] == "fake-embedding"
        calls.append(payload["input"])
        # Reverse the response order to verify correct use of the index field.
        data = [{"index": i, "embedding": [1.0, float(i + 1), 0.5]}
                for i in range(len(payload["input"]))]
        return httpx.Response(200, json={"data": data[::-1]})

    intercept_http(monkeypatch, handler)
    retriever = Retriever([document("A"), document("B", text="Power cable")], remote_config())
    assert retriever.backend == "remote_embeddings:fake-embedding"
    hits = retriever.search("WiFi")
    assert hits
    assert all(h["retrieval_scores"]["embedding_backend"] == retriever.backend for h in hits)
    retriever.search("WiFi")
    assert len(calls) == 2  # One corpus request, one cached query request.


@pytest.mark.parametrize("data,corpus_count", [
    ([{"index": 1, "embedding": [1, 0]}], 1),  # Missing index zero.
    ([{"index": 0, "embedding": []}], 1),
    ([{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [1]}], 2),
    ([{"index": 0, "embedding": [float("nan"), 0]}], 1),
])
def test_invalid_remote_embedding_shape_falls_back(monkeypatch, data, corpus_count):
    # Raw content lets the malformed NaN actually reach the embedding validator
    # instead of being rejected by the test response's JSON encoder.
    intercept_http(monkeypatch, lambda request: httpx.Response(
        200, content=json.dumps({"data": data}).encode(), headers={"content-type": "application/json"}))
    retriever = Retriever([document(str(i)) for i in range(corpus_count)], remote_config())
    assert "remote embeddings unavailable" in retriever.backend
    assert retriever.remote_error is not None
    assert retriever.search("WiFi")


def test_remote_query_failure_is_visible_on_each_returned_hit(monkeypatch):
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        if count > 1:
            raise httpx.ReadTimeout("simulated outage", request=request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0, 0]}]})

    intercept_http(monkeypatch, handler)
    retriever = Retriever([document()], remote_config())
    hits = retriever.search("WiFi")
    assert hits
    assert retriever.remote_error == "ReadTimeout"
    assert "remote query embedding unavailable" in retriever.backend
    assert all(h["retrieval_scores"]["embedding_backend"] == retriever.backend for h in hits)


def test_remote_query_dimension_change_falls_back(monkeypatch):
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        vector = [1, 0, 0] if count == 1 else [1, 0]
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": vector}]})

    intercept_http(monkeypatch, handler)
    retriever = Retriever([document()], remote_config())
    assert retriever.search("WiFi")
    assert retriever.remote_error == "ValueError"
    assert "remote query embedding unavailable" in retriever.backend


def structured_reply(arguments, name="plan_support"):
    return {"choices": [{"message": {"tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}


def valid_plan():
    return {"intent": "network", "query": "WiFi connection", "needs_device": True,
            "ticket_requested": False}


def test_plan_sends_forced_tool_and_bounded_history(monkeypatch):
    payloads = []

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=structured_reply(valid_plan()))

    intercept_http(monkeypatch, handler)
    provider = Provider(provider_settings())
    history = [{"role": "user", "content": "x" * 2000} for _ in range(10)]
    assert provider.plan("My gateway is offline", history) == valid_plan()
    payload = payloads[0]
    assert payload["tool_choice"] == {"type": "function", "function": {"name": "plan_support"}}
    assert payload["tools"][0]["function"]["parameters"]["additionalProperties"] is False
    assert len(payload["messages"]) == 8
    assert all(len(m["content"]) == 1500 for m in payload["messages"][1:-1])
    assert payload["messages"][-1]["content"] == "My gateway is offline"


@pytest.mark.parametrize("changes", [
    {"intent": "execute_shell"}, {"query": 100}, {"needs_device": "true"},
    {"ticket_requested": 1}, {"query": "   "},
    {"run_id": "another-run"}, {"customer_id": "another-customer"},
    {"approved": True},
])
def test_plan_rejects_invalid_or_extra_arguments(monkeypatch, changes):
    plan = {**valid_plan(), **changes}
    intercept_http(monkeypatch, lambda request: httpx.Response(200, json=structured_reply(plan)))
    with pytest.raises(ValueError):
        Provider(provider_settings()).plan("gateway issue", [])


def test_plan_rejects_wrong_tool_name(monkeypatch):
    intercept_http(monkeypatch, lambda request: httpx.Response(200, json=structured_reply(valid_plan(), "create_ticket")))
    with pytest.raises(ValueError):
        Provider(provider_settings()).plan("gateway issue", [])


def test_unconfigured_plan_never_sends_http(monkeypatch):
    def forbidden_client(**kwargs):
        raise AssertionError("No HTTP client should be opened")

    monkeypatch.setattr(httpx, "Client", forbidden_client)
    with pytest.raises(RuntimeError):
        Provider(provider_settings(configured=False)).plan("gateway issue", [])


def test_compose_streams_real_deltas_and_preserves_cited_context(monkeypatch):
    payloads = []
    chunks = ["Please check 2.4GHz WiFi ", "[KB-002]."]
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        *[{"choices": [{"delta": {"content": chunk}}]} for chunk in chunks],
        {"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 12}},
    ]
    stream = "\n\n".join("data: " + json.dumps(event) for event in events) + "\n\ndata: [DONE]\n\n"

    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream)

    intercept_http(monkeypatch, handler)
    deltas = []
    context = {"citations": [{"id": "KB-002", "text": "2.4GHz only"}], "device": {}, "ticket": None}
    answer, usage = Provider(provider_settings()).compose("How to connect?", context, deltas.append)
    assert answer == "".join(chunks)
    assert deltas == chunks
    assert usage == {"prompt_tokens": 30, "completion_tokens": 12}
    assert payloads[0]["stream"] is True
    submitted = json.loads(payloads[0]["messages"][1]["content"])
    assert submitted["verified_context"] == context
    assert submitted["question"] == "How to connect?"


def test_compose_empty_stream_raises_instead_of_inventing_answer(monkeypatch):
    intercept_http(monkeypatch, lambda request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, text="data: [DONE]\n\n"))
    deltas = []
    with pytest.raises(ValueError, match="Empty provider answer"):
        Provider(provider_settings()).compose("question", {}, deltas.append)
    assert deltas == []
