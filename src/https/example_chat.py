"""聊天 HTTP 接口及可供其他传输层复用的请求模型。"""

from typing import Literal
from uuid import uuid4

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from src.base.http import HttpInterface


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatState(BaseModel):
    stage: Literal["greeting", "chat"] = "greeting"
    turn_count: int = Field(default=0, ge=0)


class ChatRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    messages: list[ChatMessage] = Field(default_factory=list)
    state: ChatState = Field(default_factory=ChatState)

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value):
        if not value.strip() or "^" in value:
            raise ValueError("request_id 不能为空或包含 ^")
        return value

    @model_validator(mode="after")
    def validate_latest_message(self):
        if self.messages:
            latest = self.messages[-1]
            if latest.role != "user" or not latest.content.strip():
                raise ValueError("非空 messages 的最后一项必须是 content 非空的 user 消息")
        return self


class ExampleChatHttp(HttpInterface):
    def define_request_format(self):
        return ChatRequest

    def get_request_id(self, req):
        return req["request_id"]

    def gen_request(self, request_id, req):
        return {
            "request_id": request_id,
            "messages": req["messages"],
            "state": req["state"],
        }

    def process_inference_results(self, request_id, req, inference_results):
        return inference_results

    def execution_fail_response(self, request_id, error_message):
        return JSONResponse(
            status_code=500,
            content={"request_id": request_id, "error": "聊天处理失败，请按 request_id 查看日志。"},
        )
