"""两个示例阶段复用同一个回复接口。"""

import json

from src.base.reply import ReplyModule


class ExampleReply(ReplyModule):
    def initialize_prompt(self):
        return (
            "[EXAMPLE_REPLY]\n"
            "你是友善的通用聊天助手。根据输入中的 messages、intent 和 knowledge 回复。"
            "stage 为 greeting 时先简短问候；stage 为 chat 时回应最新用户消息。"
            "knowledge 为空时无需引用知识。仅输出 JSON 对象，answer 字段为回复字符串。\n"
            "输入JSON：\n{payload}\n"
        )

    def process_inference_results(self, request_id, inference_results):
        result = json.loads(inference_results)
        answer = result.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("回复模块必须返回非空 answer 字符串")
        return answer.strip()
