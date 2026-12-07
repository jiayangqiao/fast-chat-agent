"""Optional Gradio text UI using the same request contract as HTTP."""

from uuid import uuid4

from src.base.front import FrontInterface, gr
from src.https.example_chat import ChatRequest
from src.stores.example_store import ExampleStore


class ExampleFront(FrontInterface):
    """Keep browser history and conversation state local to each Gradio session."""

    def main(self):
        if gr is None:
            raise RuntimeError("Install requirements-ui.txt to enable the Gradio frontend.")
        with gr.Blocks(title="fast-chat-kuaishou") as demo:
            gr.Markdown("# 通用聊天示例\n输入一条消息，体验思考、回复和评估流程。")
            state = gr.State({"stage": "greeting", "turn_count": 0})
            chatbot = gr.Chatbot(value=[], type="messages", show_label=False)
            with gr.Row():
                message = gr.Textbox(placeholder="输入消息", show_label=False, scale=8)
                send = gr.Button("发送", variant="primary")
                clear = gr.Button("清空对话")
            inputs = [message, chatbot, state]
            outputs = [message, chatbot, state]
            message.submit(self.submit_message, inputs=inputs, outputs=outputs)
            send.click(self.submit_message, inputs=inputs, outputs=outputs)
            clear.click(self.clear_session, outputs=outputs, queue=False)
        return demo

    async def submit_message(self, message, history, state):
        if not message or not message.strip():
            return "", history or [], state
        messages = [dict(item) for item in history or []]
        messages.append({"role": "user", "content": message.strip()})
        request = ChatRequest(
            request_id=str(uuid4()), messages=messages, state=state or {}
        ).model_dump()
        result = await self.chat_application.request_preprocess(
            request_id=request["request_id"], request_inputs=request
        )
        messages.append({"role": "assistant", "content": result["answer"]})
        return "", messages, result["state"]

    @staticmethod
    def clear_session():
        return "", [], {"stage": "greeting", "turn_count": 0}

    def gen_request(self, request_id, chat_contents, user_reply, store):
        """Retain the base adapter contract for custom front-end extensions."""
        messages = [dict(item) for item in chat_contents or []]
        text = user_reply if isinstance(user_reply, str) else getattr(user_reply, "text", "")
        if text:
            messages.append({"role": "user", "content": text})
        return ChatRequest(
            request_id=request_id or str(uuid4()),
            messages=messages,
            state={"stage": store.stage, "turn_count": store.turn_count},
        ).model_dump()

    def set_store_class(self):
        return ExampleStore

    def update_store(self, request_id, inference_results, store):
        store.stage = inference_results["state"]["stage"]
        store.turn_count = inference_results["state"]["turn_count"]
        return store

    def process_inference_results(self, request_id, req, inference_results):
        return inference_results
