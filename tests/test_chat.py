"""端到端检查通用聊天示例的 HTTP 契约和状态隔离。"""

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from main import create_app
from src.apps.example_chat import ExampleChatApp
from src.privates.demo_model import DemoPrivateModel


@pytest.fixture()
def app():
    return create_app()


@pytest.fixture()
def client(app):
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_health_does_not_run_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_empty_history_returns_welcome_and_generated_request_id(client):
    response = client.post("/chat", json={"messages": []})
    body = response.json()
    assert response.status_code == 200
    assert body["request_id"]
    assert body["answer"]
    assert body["stage"] == "greeting"
    assert body["state"] == {"stage": "greeting", "turn_count": 0}
    assert body["evaluation"]["is_valid"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {"state": {"stage": "unknown"}},
        {"messages": [{"role": "assistant", "content": "先说你好"}]},
        {"messages": [{"role": "user", "content": "   "}]},
        {"messages": "not-a-list"},
        {"messages": [{"role": "user"}]},
        {"messages": [{"role": "system", "content": "unsupported role"}]},
        {"request_id": ""},
    ],
)
def test_invalid_state_and_message_shape_is_rejected(client, payload):
    response = client.post("/chat", json=payload)
    assert response.status_code == 422


def test_positional_model_argument_is_preserved():
    application = ExampleChatApp("positional-model", 18868, 18869, "", None, DemoPrivateModel)
    assert application.gpt_model is DemoPrivateModel
    assert application.gpt_model_name is None


def test_positional_model_name_does_not_inject_demo_model():
    application = ExampleChatApp("positional-model-name", 18868, 18869, "", "example-model")
    assert application.gpt_model is None
    assert application.gpt_model_name == "example-model"


def test_multi_turn_state_is_returned_and_consumed(client):
    first = client.post("/chat", json={"messages": []}).json()
    second = client.post(
        "/chat",
        json={
            "request_id": "turn-2",
            "messages": [{"role": "user", "content": "你好"}],
            "state": first["state"],
        },
    )
    body = second.json()
    assert second.status_code == 200
    assert body["request_id"] == "turn-2"
    assert body["stage"] == "chat"
    assert body["state"]["turn_count"] == 1


def test_think_reply_evaluate_chain_is_executed(client, monkeypatch):
    calls = []
    original = DemoPrivateModel.inference

    def record(self, request_id, prompt):
        calls.append(prompt.split("\n", 1)[0])
        return original(self, request_id, prompt)

    monkeypatch.setattr(DemoPrivateModel, "inference", record)
    response = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "你是谁？"}]},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["answer"]
    assert set(body["evaluation"]) == {"is_valid", "reason"}
    assert body["evaluation"]["is_valid"] is True
    assert calls == ["[EXAMPLE_THINK]", "[EXAMPLE_REPLY]", "[EXAMPLE_EVALUATE]"]


def test_model_failure_is_http_500(monkeypatch, client):
    def fail(self, request_id, prompt):
        raise RuntimeError("intentional test failure")

    monkeypatch.setattr(DemoPrivateModel, "inference", fail)
    response = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 500


def test_parallel_requests_do_not_share_store_state(app):
    def request(index):
        with TestClient(app, raise_server_exceptions=False) as test_client:
            response = test_client.post(
                "/chat",
                json={"messages": [{"role": "user", "content": f"message-{index}"}]},
            )
            return response.status_code, response.json()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(request, range(4)))

    assert all(status == 200 for status, _ in results)
    assert {body["answer"] for _, body in results} == {
        f"我收到了你的消息：“message-{index}”。" for index in range(4)
    }
    assert all(body["state"] == {"stage": "chat", "turn_count": 1} for _, body in results)
