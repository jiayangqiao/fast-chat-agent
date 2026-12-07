"""仅在一次推理中使用的会话数据。"""

from src.base.store import Store


class ExampleStore(Store):
    def __init__(self):
        self.messages = []
        self.stage = "greeting"
        self.turn_count = 0
        self.intent = "greeting"
        self.knowledge = ""

    @property
    def latest_user_message(self):
        return next(
            (message["content"] for message in reversed(self.messages)
             if message["role"] == "user"),
            "",
        )
