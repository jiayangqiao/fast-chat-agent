"""演示对生成回复进行简单格式质量检查。"""

import json

from src.base.evaluate import EvaluateModule


class ExampleEvaluate(EvaluateModule):
    def initialize_prompt(self):
        return (
            "[EXAMPLE_EVALUATE]\n"
            "检查输入中的 answer 是否是非空且可读的回复。"
            "这是框架流程演示，不是内容安全审核。"
            "仅输出 JSON 对象，包含布尔字段 is_valid 和字符串字段 reason。\n"
            "输入JSON：\n{payload}\n"
        )

    def process_inference_results(self, request_id, inference_results):
        result = json.loads(inference_results)
        if not isinstance(result.get("is_valid"), bool):
            raise ValueError("评估模块必须返回布尔字段 is_valid")
        if not isinstance(result.get("reason"), str):
            raise ValueError("评估模块必须返回字符串字段 reason")
        return {"is_valid": result["is_valid"], "reason": result["reason"]}
