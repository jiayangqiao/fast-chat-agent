"""Optional integrations: local UI/RPC and a mocked knowledge source only."""

import asyncio
import socket

import pytest
from fastapi.testclient import TestClient

from main import create_app
from src import config
from src.privates.demo_model import DemoPrivateModel


@pytest.fixture(autouse=True)
def isolated_options(monkeypatch):
    for option in ("ENABLE_GRADIO", "ENABLE_RPC", "ENABLE_QUERY", "ENABLE_ES"):
        monkeypatch.setattr(config, option, False)
    monkeypatch.setattr(config, "MODEL_BACKEND", "demo")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")


def test_ui_builds_without_inference_and_resets_session(monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setattr(config, "ENABLE_GRADIO", True)
    calls = []
    original = DemoPrivateModel.inference

    def record(self, request_id, prompt):
        calls.append(request_id)
        return original(self, request_id, prompt)

    monkeypatch.setattr(DemoPrivateModel, "inference", record)
    app = create_app()
    assert not calls
    front = app.state.chat_application.front_interfaces["example_front"]
    with TestClient(app) as client:
        assert client.get("/ui/").status_code == 200

    state = {"stage": "greeting", "turn_count": 0}
    message, history, first_state = asyncio.run(front.submit_message("你好", [], state))
    assert message == ""
    assert [item["role"] for item in history] == ["user", "assistant"]
    assert first_state == {"stage": "chat", "turn_count": 1}
    assert state == {"stage": "greeting", "turn_count": 0}

    _, second_history, second_state = asyncio.run(front.submit_message("下一轮", history, first_state))
    assert second_state["turn_count"] == 2
    assert len(second_history) == 4
    assert len(history) == 2
    assert front.clear_session() == ("", [], {"stage": "greeting", "turn_count": 0})
    assert asyncio.run(front.submit_message(" ", history, first_state)) == ("", history, first_state)


def test_local_rpc_roundtrip_validation_and_shutdown(monkeypatch):
    grpc = pytest.importorskip("grpc")
    from src.rpcs import chat_pb2, chat_pb2_grpc

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    monkeypatch.setattr(config, "ENABLE_RPC", True)
    monkeypatch.setattr(config, "RPC_BACKEND", "local")
    monkeypatch.setattr(config, "HOST", "127.0.0.1")
    monkeypatch.setattr(config, "RPC_PORT", port)
    app = create_app()
    application = app.state.chat_application
    assert getattr(application, "grpc_server", None) is None
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        stub = chat_pb2_grpc.ExampleChatServiceStub(channel)
        with TestClient(app):
            grpc.channel_ready_future(channel).result(timeout=5)
            welcome = stub.Chat(chat_pb2.ChatRequest(), timeout=5)
            assert welcome.request_id
            assert welcome.answer
            assert welcome.state.stage == "greeting"
            assert welcome.evaluation.is_valid
            reply = stub.Chat(chat_pb2.ChatRequest(
                request_id="rpc-roundtrip",
                messages=[chat_pb2.ChatMessage(role="user", content="你好")],
                state=welcome.state,
            ), timeout=5)
            assert reply.request_id == "rpc-roundtrip"
            assert reply.state.turn_count == 1
            assert reply.state.stage == "chat"
            assert reply.answer and not reply.error
            with pytest.raises(grpc.RpcError) as invalid:
                stub.Chat(chat_pb2.ChatRequest(
                    request_id="rpc-invalid",
                    messages=[chat_pb2.ChatMessage(role="assistant", content="invalid")],
                ), timeout=5)
            assert invalid.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "rpc-invalid" in invalid.value.details()
            with pytest.raises(grpc.RpcError) as invalid_state:
                stub.Chat(chat_pb2.ChatRequest(
                    state=chat_pb2.ChatState(stage="unknown"),
                ), timeout=5)
            assert invalid_state.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            def fail_model(*args, **kwargs):
                raise RuntimeError("intentional RPC model failure")
            monkeypatch.setattr(DemoPrivateModel, "inference", fail_model)
            with pytest.raises(grpc.RpcError) as failure:
                stub.Chat(chat_pb2.ChatRequest(request_id="rpc-failure"), timeout=5)
            assert failure.value.code() == grpc.StatusCode.INTERNAL
            assert "rpc-failure" in failure.value.details()
        assert application.grpc_server is None
        assert not application._services_started
        with pytest.raises(grpc.RpcError):
            stub.Chat(chat_pb2.ChatRequest(), timeout=0.5)


def test_query_missing_configuration_is_actionable(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_QUERY", True)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", "")
    monkeypatch.setattr(config, "AZURE_OPENAI_API_BASE", "")
    monkeypatch.setattr(config, "EMBEDDING_MODEL_NAME", "")
    monkeypatch.setattr(config, "VEARCH_CONFIG", {})
    with pytest.raises(RuntimeError, match="ENABLE_QUERY=1 requires:.*OPENAI_API_KEY.*VEARCH_ROUTER_URL"):
        create_app()


def test_query_build_is_lazy_and_results_reach_reply(monkeypatch):
    from src.base import query

    monkeypatch.setattr(config, "ENABLE_QUERY", True)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", "local-test-key")
    monkeypatch.setattr(config, "AZURE_OPENAI_API_BASE", "http://embedding.invalid/v1")
    monkeypatch.setattr(config, "EMBEDDING_MODEL_NAME", "test-embedding")
    monkeypatch.setattr(config, "VEARCH_CONFIG", {
        "master_url": "http://vearch.invalid",
        "router_url": "http://vearch.invalid",
        "db_name": "examples",
        "space_name": "knowledge",
    })
    monkeypatch.setattr(query._Embedding, "get_embedding_model", staticmethod(lambda *args, **kwargs: object()))
    calls = []

    def embed(self, text):
        calls.append(("embedding", text))
        return [0.1, 0.2]

    def search(self, **kwargs):
        calls.append(("search", kwargs))
        return {"hits": {"hits": [{"_source": {"content": "这是一条示例知识"}}]}}

    monkeypatch.setattr(query._Embedding, "http_embed_query", embed)
    monkeypatch.setattr(query._Vearch, "search_document", search)
    app = create_app()
    assert not calls
    with TestClient(app) as client:
        assert client.post("/chat", json={"messages": []}).status_code == 200
        assert not calls
        response = client.post("/chat", json={"messages": [{"role": "user", "content": "知识？"}]})
    assert response.status_code == 200
    assert "这是一条示例知识" in response.json()["answer"]
    assert calls[0] == ("embedding", "知识？")
    assert calls[1][1]["query_field"] == "content_vector"
    module = app.state.chat_application.query_modules["example_knowledge"]["module"]
    assert module.query(
        request_id="sync-query", query_content="同步查询", query_field="content_vector",
        top_k=3, result_fields=["content"],
    ) == ["这是一条示例知识"]


def test_private_model_stream_preserves_request_id_and_chunks():
    from src.base.private import PrivateModel
    from src.base.chain import LLMChainModule

    received = []

    class StreamingModel(PrivateModel):
        def inference(self, request_id, prompt):
            received.append((request_id, prompt))
            yield "hello"
            yield " world"

    model = StreamingModel()
    assert model.invoke("a prompt^call-id") == "hello world"
    assert received.pop() == ("call-id", "a prompt")
    assert list(model.stream("a prompt^stream-id")) == ["hello", " world"]
    assert received.pop() == ("stream-id", "a prompt")
    chain = LLMChainModule.from_llm(model, "{question}^{_request_id}", verbose=False)
    prompt = asyncio.run(chain.get_composed_prompt(
        include_request_id=True, question="chain prompt", _request_id="chain-id"
    ))
    assert list(model.stream(prompt)) == ["hello", " world"]
    assert received.pop() == ("chain-id", "chain prompt")
