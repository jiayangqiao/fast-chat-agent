"""Small protobuf RPC adapter used by the optional local/KESS servers."""
from __future__ import annotations

import asyncio
import inspect
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, Generator, Type, Union

try:
    from google.protobuf import message as _message
    from google.protobuf.json_format import MessageToDict, ParseDict
except ImportError:  # HTTP-only installations need not install protobuf.
    class _Message:
        pass
    class _MessageNamespace:
        Message = _Message
    _message = _MessageNamespace()
    MessageToDict = ParseDict = None


class RpcInterface(ABC):
    module_type = "rpc"

    def __init__(self) -> None:
        self.module_type = "rpc"
        self.request_format = self.define_request_format()
        self.return_format = self.define_return_format()
        if not isinstance(self.request_format, type) or not issubclass(self.request_format, _message.Message):
            raise TypeError("define_request_format must return a protobuf message class")
        if not isinstance(self.return_format, type) or not issubclass(self.return_format, _message.Message):
            raise TypeError("define_return_format must return a protobuf message class")

    @abstractmethod
    def define_request_format(self) -> Type[_message.Message]:
        pass

    @abstractmethod
    def define_return_format(self) -> Type[_message.Message]:
        pass

    @abstractmethod
    def get_request_id(self, req: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    def gen_request(self, request_id: str, req: Dict[str, Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    def process_inference_results(self, request_id: str, req: Dict[str, Any], inference_results: Any) -> Union[_message.Message, Dict[str, Any], Generator]:
        pass

    @abstractmethod
    def execution_fail_response(self, request_id: str, error_message: str) -> Union[_message.Message, Dict[str, Any]]:
        pass

    def _message_to_dict(self, request: _message.Message) -> Dict[str, Any]:
        if MessageToDict is None:
            raise RuntimeError("Install requirements-rpc.txt to use protobuf RPC.")
        return MessageToDict(request, preserving_proto_field_name=True)

    def _coerce_response(self, value: Any) -> _message.Message:
        if isinstance(value, self.return_format):
            return value
        if isinstance(value, dict):
            if ParseDict is None:
                raise RuntimeError("Install requirements-rpc.txt to use protobuf RPC.")
            return ParseDict(value, self.return_format())
        raise TypeError(f"RPC result must be {self.return_format.__name__} or dict, got {type(value).__name__}")

    @staticmethod
    def _run(value: Any) -> Any:
        return asyncio.run(value) if inspect.isawaitable(value) else value

    def initialize_interface(self):
        """Return a synchronous unary handler for grpc's thread pool."""
        def _process(service, request, context):
            request_id = str(uuid.uuid4())
            interface = None
            validating_request = True
            try:
                interface = service.rpc_interfaces[type(request).__name__]
                req = interface._message_to_dict(request)
                request_id = interface.get_request_id(req) or request_id
                request_inputs = interface._run(interface.gen_request(request_id, req))
                validating_request = False
                inference = interface.chat_application.request_preprocess(request_id=request_id, request_inputs=request_inputs)
                inference_result = interface._run(inference)
                response = interface.process_inference_results(request_id, req, inference_result)
                return interface._coerce_response(interface._run(response))
            except Exception as exc:
                if interface is None:
                    raise
                from src.base.log import Logger
                Logger(application_name=getattr(interface, "application_name", "unknown")).write(
                    status="fail", request_id=request_id,
                    module_name=getattr(interface, "module_name", "unknown"),
                    module_type="rpc", error=str(exc),
                )
                if context is not None:
                    import grpc
                    invalid = validating_request and isinstance(exc, (ValueError, TypeError))
                    context.set_code(grpc.StatusCode.INVALID_ARGUMENT if invalid else grpc.StatusCode.INTERNAL)
                    context.set_details(f"{'Invalid request' if invalid else 'Chat processing failed'}; request_id={request_id}")
                response = interface.execution_fail_response(request_id, str(exc))
                return interface._coerce_response(interface._run(response))
        _process.__name__ = getattr(self, "function_name", "_process")
        return _process
