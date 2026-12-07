from typing import Any
from typing import Dict
from uuid import uuid4
from pydantic import BaseModel, Field, field_validator
from src.base.http import HttpInterface
from src.base.log import parse_datetime


class ESLogHttpService(HttpInterface):
    """
    Default HTTP service enabled in fast chat, providing convenience for developers to query logs.
    """
    def define_request_format(self) -> type(Any):
        """
        Defines the type of the log query interface.

        Returns:
            type(Any): The RequestFormat class which defines the structure of the request.
        """
        class RequestFormat(BaseModel):
            # Tuple representing the time zone for the log query.
            time_zone: tuple[str, str]
            request_id: str = Field(default_factory=lambda: str(uuid4()))

            # List of strings representing the contents to be queried in the logs.
            query_contents: list[str] = Field(default_factory=list)

            @field_validator("time_zone")
            @classmethod
            def validate_time_zone(cls, value):
                start, end = (parse_datetime(item) for item in value)
                if start > end:
                    raise ValueError("time_zone start must not be later than end")
                return value

        return RequestFormat

    def gen_request(self, request_id: str, req: Dict) -> Dict:
        """
        Generates the input parameters for the log request.

        Args:
            req (Dict): The data from the request interface.

        Returns:
            Dict: The input parameters for the log query feature.
        """
        return {
            "request_id": request_id,
            "time_zone": req.get("time_zone"),
            "query_contents": req.get("query_contents"),
            # A constant code indicating the request is for the log feature.
            "fast_chat_code": "es_log"
        }

    def process_inference_results(self, request_id: str, req: dict, inference_results: Any) -> Any:
        """
        Returns the query results to the caller of the /log interface.

        Args:
            req: the request data.
            inference_results (Any): The results of the log query.

        Returns:
            Any: The results of the log query.
        """
        return inference_results

    def get_request_id(self, req: dict):
        return req["request_id"]

    def execution_fail_response(self, request_id: str, error_message: str) -> Any:
        return {"request_id": request_id, "error": error_message}
