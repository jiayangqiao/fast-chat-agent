"""无需网络或密钥的确定性模型，供验证完整模块生命周期使用。"""

import json

from src.base.private import PrivateModel


class DemoPrivateModel(PrivateModel):
    def inference(self, request_id, prompt):
        """识别示例提示词并返回 JSON；可用真实模型替换此类。"""
        if not isinstance(prompt, str):
            raise TypeError("本地示例模型仅支持文本提示词")
        task, separator, raw_payload = prompt.partition("输入JSON：\n")
        if not separator:
            raise ValueError("本地示例模型仅支持框架自带的示例提示词")
        payload = json.loads(raw_payload)
        messages = payload.get("messages", [])
        latest = next(
            (message["content"] for message in reversed(messages)
             if message["role"] == "user"),
            "",
        )
        if task.startswith("[EXAMPLE_THINK]"):
            if not latest:
                intent = "greeting"
            elif any(marker in latest for marker in ("?", "？", "什么", "怎么", "如何", "为何")):
                intent = "question"
            else:
                intent = "chat"
            result = {"intent": intent}
        elif task.startswith("[EXAMPLE_REPLY]"):
            if payload.get("stage") == "greeting":
                answer = "你好！我是示例聊天助手。发送一条消息即可体验完整的对话流程。"
            else:
                answer = f"我收到了你的消息：“{latest}”。"
                knowledge = payload.get("knowledge", "")
                if knowledge:
                    answer += f"可参考的示例知识：{knowledge}"
            result = {"answer": answer}
        elif task.startswith("[EXAMPLE_EVALUATE]"):
            answer = payload.get("answer", "")
            is_valid = isinstance(answer, str) and bool(answer.strip())
            result = {"is_valid": is_valid, "reason": "回复非空" if is_valid else "回复为空"}
        else:
            raise ValueError("未知的本地示例任务")
        return json.dumps(result, ensure_ascii=False)
