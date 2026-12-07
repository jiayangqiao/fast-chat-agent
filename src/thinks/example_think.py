"""演示从聊天历史提取意图的思考模块。"""

import json

from src.base.think import ThinkModule


class ExampleThink(ThinkModule):
    def initialize_prompt(self):
        return (
            "[EXAMPLE_THINK]\n"
            "根据输入中的 messages 判断最新用户消息的意图。"
            "没有用户消息时为 greeting；询问问题时为 question；其他为 chat。"
            "仅输出 JSON 对象，其中 intent 的值必须是上述三个字符串之一。\n"
            "输入JSON：\n{payload}\n"
        )

    def process_inference_results(self, request_id, inference_results):
        result = json.loads(inference_results)
        intent = result.get("intent")
        if intent not in {"greeting", "question", "chat"}:
            raise ValueError("思考模块返回了无效的 intent")
        return {"intent": intent}
