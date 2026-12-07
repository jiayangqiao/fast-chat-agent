"""Regression checks for reusable framework behavior and optional services."""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from main import create_app
from src import config
from src.base import log
from src.base.es_service import ESLogHttpService
from src.base.service import LogHttpService
from src.base.utils import async_check_setup, trans_prompt_format


def test_build_is_idempotent():
    app = create_app()
    application = app.state.chat_application
    routes = list(app.routes)
    assert application.build() is app
    assert app.routes == routes


def test_log_endpoint_reads_json_without_logging_its_results(tmp_path, monkeypatch):
    monkeypatch.setattr(log, "LOGGING_DIR", str(tmp_path))
    record = {"start_timestamp": "2026-01-02 12:00:00,000", "request_id": "log-check"}
    log_path = tmp_path / "fastchat.log"
    contents = json.dumps(record) + "\n"
    log_path.write_text(contents)
    with TestClient(create_app()) as client:
        response = client.post(
            "/log",
            json={"time_zone": ["2026-01-01", "2026-01-03"], "query_contents": ["log-check"]},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["num"] == 1
    assert list(body["data"].values()) == [record]
    assert log_path.read_text() == contents


@pytest.mark.parametrize("asynchronous_setup", [False, True])
def test_async_module_initializes_on_first_call(asynchronous_setup):
    class Module:
        setup_calls = 0

        def setup(self):
            self.setup_calls += 1
            self.chatbot = "ready"

        @async_check_setup
        async def call(self):
            return self.chatbot

    if asynchronous_setup:
        original_setup = Module.setup

        async def setup(self):
            original_setup(self)

        Module.setup = setup

    module = Module()
    assert asyncio.run(module.call()) == "ready"
    assert asyncio.run(module.call()) == "ready"
    assert module.setup_calls == 1


@pytest.mark.parametrize("keyword_call", [False, True])
def test_prompt_conversion_preserves_request_id(keyword_call):
    class Model:
        @trans_prompt_format
        def inference(self, request_id, prompt):
            return request_id, prompt

    model = Model()
    prompt = "Human: [{'type': 'text', 'text': 'hello'}]"
    result = (
        model.inference(request_id="prompt-check", prompt=prompt)
        if keyword_call else model.inference("prompt-check", prompt)
    )
    assert result == ("prompt-check", [{"type": "text", "text": "hello"}])
    assert model.inference("plain-check", "Human: ordinary text") == (
        "plain-check", "Human: ordinary text"
    )


def test_missing_kess_configuration_fails_before_import(monkeypatch):
    application = create_app().state.chat_application
    application.ServiceClass = type("Service", (), {})
    application.add_servicer_to_server = lambda service, server: None
    application.rpc_interfaces = {
        "example": SimpleNamespace(
            initialize_interface=lambda: lambda request, context: None,
            request_format=type("Request", (), {}),
            function_name="chat",
        )
    }
    application.grpc_name = ""
    monkeypatch.setattr(config, "RPC_BACKEND", "kess")
    monkeypatch.setattr(config, "KESS_BIZ_DEF", "")
    with pytest.raises(ValueError, match="GRPC_NAME and KESS_BIZ_DEF"):
        application._start_services()


def test_default_app_needs_no_optional_imports_or_network():
    script = """
import builtins
import socket
import sys

original_import = builtins.__import__
blocked = ('gradio', 'pyaudio', 'elasticsearch', 'kess', 'grpc', 'google.protobuf')

def guarded_import(name, *args, **kwargs):
    if any(name == prefix or name.startswith(prefix + '.') for prefix in blocked):
        raise AssertionError('unexpected optional import: ' + name)
    return original_import(name, *args, **kwargs)

def block_network(*args, **kwargs):
    raise AssertionError('default demo attempted a network connection')

builtins.__import__ = guarded_import
socket.socket.connect = block_network
socket.create_connection = block_network
from fastapi.testclient import TestClient
from main import create_app

with TestClient(create_app()) as client:
    assert client.get('/health').status_code == 200
    response = client.post('/chat', json={'messages': []})
    assert response.status_code == 200
    assert response.json()['request_id']

assert not {'src.base.query', 'src.base.rpc', 'src.base.front', 'src.base.es_log'} & sys.modules.keys()
"""
    environment = os.environ.copy()
    environment.update(MODEL_BACKEND="demo", ENABLE_RPC="0", ENABLE_QUERY="0", ENABLE_GRADIO="0", ENABLE_ES="0")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("service_class", [LogHttpService, ESLogHttpService])
@pytest.mark.parametrize("payload", [
    {"time_zone": ["2026-01-01"]},
    {"time_zone": ["2026-01-01", "2026-01-02", "2026-01-03"]},
    {"time_zone": ["not-a-date", "2026-01-02"]},
    {"time_zone": ["2026-01-03", "2026-01-02"]},
    {"time_zone": ["2026-01-01", "2026-01-02"], "query_contents": [123]},
])
def test_invalid_log_queries_return_422(service_class, payload):
    service = service_class()
    service.path = "/logs"
    service.request_format = service.define_request_format()
    service.initialize_interface()
    app = FastAPI()
    app.include_router(service)
    with TestClient(app) as client:
        assert client.post("/logs", json=payload).status_code == 422


@pytest.fixture()
def es_log_module(monkeypatch):
    """Load the optional adapter with an ES client double, without installing ES."""
    dependency = ModuleType("elasticsearch")
    dependency.Elasticsearch = Mock()
    monkeypatch.setitem(sys.modules, "elasticsearch", dependency)
    path = Path(__file__).resolve().parents[1] / "src/base/es_log.py"
    spec = importlib.util.spec_from_file_location("_es_log_test_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("backend", ["file", "es"])
def test_remote_logs_preserve_https_and_merge_all_records(backend, es_log_module, tmp_path, monkeypatch):
    module = log if backend == "file" else es_log_module
    logger = module.Logger()
    main_thread = threading.get_ident()
    barrier = threading.Barrier(2)

    def post(url, json, timeout):
        assert threading.get_ident() != main_thread
        assert url.startswith("https://")
        assert url.endswith("/log" if backend == "file" else "/es_log")
        assert timeout == (3.05, 30)
        assert json["query_contents"] == ["needle"]
        barrier.wait(timeout=5)
        return SimpleNamespace(status_code=200, json=lambda: {"data": {"0": {"source": url}}})

    monkeypatch.setattr(module.requests, "post", post)
    output = tmp_path / "new" / "nested"
    asyncio.run(logger.request_log(
        ["https://first.example/", "https://second.example"],
        ("2026-01-01", "2026-01-02"),
        "needle",
        log_folder_path=str(output),
    ))
    files = list(output.glob("merged-data-*.json"))
    assert len(files) == 1
    records = json.loads(files[0].read_text())
    assert len(records) == 2
    assert len({record["source"] for record in records.values()}) == 2


def test_es7_uses_typeless_mapping_and_standard_dates(es_log_module):
    logger = es_log_module.Logger()
    logger.es.indices.exists.return_value = False
    assert logger.create_table() is True
    body = logger.es.indices.create.call_args.kwargs["body"]
    assert set(body["mappings"]) == {"properties"}
    logger.write(
        "success", start_timestamp="2026-01-02 12:00:00,123",
        end_timestamp="2026-01-02 12:00:00,456", request_id="es-check",
    )
    parameters = logger.es.index.call_args.kwargs
    assert set(parameters) == {"index", "body"}
    assert parameters["body"]["start_timestamp"] == "2026-01-02T12:00:00.123000"
    assert parameters["body"]["end_timestamp"] == "2026-01-02T12:00:00.456000"
