"""Register the optional unary protobuf endpoint using the HTTP validation model."""

from uuid import uuid4

from src import config
from src.base.rpc import RpcInterface
from src.https.example_chat import ChatRequest


def register_rpc(application):
    try:
        from . import chat_pb2, chat_pb2_grpc
    except ImportError as exc:
        raise RuntimeError(
            "Install requirements-rpc.txt, then run: python -m src.rpcs.generate_proto"
        ) from exc

    class ChatRpc(RpcInterface):
        def define_request_format(self):
            return chat_pb2.ChatRequest

        def define_return_format(self):
            return chat_pb2.ChatResponse

        def get_request_id(self, req):
            return req.get("request_id") or str(uuid4())

        def gen_request(self, request_id, req):
            return ChatRequest.model_validate({**req, "request_id": request_id}).model_dump()

        def process_inference_results(self, request_id, req, inference_results):
            return chat_pb2.ChatResponse(**inference_results)

        def execution_fail_response(self, request_id, error_message):
            return chat_pb2.ChatResponse(
                request_id=request_id,
                error="聊天处理失败，请按 request_id 查看日志。",
            )

    application.ServiceClass = chat_pb2_grpc.ExampleChatServiceServicer
    application.add_servicer_to_server = chat_pb2_grpc.add_ExampleChatServiceServicer_to_server
    application.grpc_name = config.GRPC_NAME
    application.add_rpc_interface(ChatRpc(), function_name="Chat", module_name="example_chat_rpc")
