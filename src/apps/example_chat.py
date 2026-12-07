"""使用基础生命周期的通用聊天示例。"""

import copy
import inspect
import json

from fastapi import FastAPI

from src import config
from src.base.app import ChatApplication
from src.evaluates.example_evaluate import ExampleEvaluate
from src.https.example_chat import ExampleChatHttp
from src.privates.demo_model import DemoPrivateModel
from src.replys.example_reply import ExampleReply
from src.stores.example_store import ExampleStore
from src.thinks.example_think import ExampleThink


class ExampleChatApp(ChatApplication):
    def __init__(self, *args, **kwargs):
        arguments = inspect.signature(ChatApplication.__init__).bind_partial(self, *args, **kwargs)
        if arguments.arguments.get("model") is None and arguments.arguments.get("model_name") is None:
            arguments.arguments["model"] = DemoPrivateModel
        super().__init__(*arguments.args[1:], **arguments.kwargs)

    def initialize(self):
        self.add_think_module(ExampleThink(), module_name="intent")
        self.add_reply_module(ExampleReply(), module_name="greeting", is_initial_stage=True)
        self.add_reply_module(ExampleReply(), module_name="chat")
        self.add_evaluate_module(ExampleEvaluate(), module_name="quality")
        self.add_http_interface(ExampleChatHttp(), path="/chat", module_name="example_chat")

        if self.app is None:
            self.app = FastAPI(title="fast-chat-kuaishou")

        @self.app.get("/health", tags=["health"])
        async def health():
            return {"status": "ok"}

        if getattr(config, "ENABLE_GRADIO", False):
            from src.fronts.example_front import ExampleFront
            self.add_front_interface(ExampleFront(), module_name="example_front", path="/ui")
        if getattr(config, "ENABLE_QUERY", False):
            from src.querys.example_query import register_query
            register_query(self)
        if getattr(config, "ENABLE_RPC", False):
            from src.rpcs.example_rpc import register_rpc
            register_rpc(self)

    def set_store_class(self, request_id):
        return ExampleStore

    def request_preprocess(self, request_id, request_inputs):
        return self.inference

    def load_store(self, request_id, inference_inputs, store):
        store.messages = copy.deepcopy(inference_inputs.get("messages", []))
        state = inference_inputs.get("state", {})
        store.stage = state.get("stage", "greeting")
        store.turn_count = state.get("turn_count", 0)
        return store

    def update_original_chat_stage(self, request_id, inference_inputs, store):
        return store.stage

    def gen_think_and_query_inputs(self, request_id, store, inference_inputs,
                                   think_results, query_results, current_round_index):
        inputs = {"intent": {"payload": json.dumps({"messages": store.messages}, ensure_ascii=False)}}
        if "example_knowledge" in self.query_modules and store.latest_user_message:
            inputs["example_knowledge"] = {"query_content": store.latest_user_message}
        return inputs

    def update_store(self, request_id, store, think_results, query_results,
                     original_chat_stage, inference_inputs):
        store.intent = think_results["intent"]["intent"]
        store.knowledge = "\n".join(query_results.get("example_knowledge", []))
        if store.messages:
            store.turn_count += 1
        return store

    def update_chat_stage(self, request_id, store, think_results, query_results,
                          original_chat_stage, inference_inputs):
        store.stage = "chat" if store.messages else "greeting"
        return store.stage

    def gen_reply_inputs(self, request_id, current_chat_stage, store, think_results,
                         query_results, original_chat_stage, inference_inputs):
        payload = {
            "messages": store.messages,
            "stage": current_chat_stage,
            "intent": store.intent,
            "knowledge": store.knowledge,
        }
        return {current_chat_stage: {"payload": json.dumps(payload, ensure_ascii=False)}}

    def gen_evaluate_inputs(self, request_id, reply_results, current_chat_stage, store,
                            think_results, query_results, original_chat_stage, inference_inputs):
        return {"quality": {"payload": json.dumps({"answer": reply_results}, ensure_ascii=False)}}

    def process_inference_results(self, request_id, evaluate_results, reply_results,
                                  current_chat_stage, store, think_results, query_results,
                                  original_chat_stage, inference_inputs):
        return {
            "request_id": request_id,
            "answer": reply_results,
            "stage": current_chat_stage,
            "state": {"stage": current_chat_stage, "turn_count": store.turn_count},
            "evaluation": evaluate_results["quality"],
        }
