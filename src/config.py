"""Environment configuration. Importing this module does not connect to services."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    if value.strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if value.strip().lower() in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"{name} must be a boolean (0/1 or false/true)")


def env_port(name: str, default: int) -> int:
    port = int(os.getenv(name, str(default)))
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} must be between 1 and 65535")
    return port


MAIN_PATH = str(ROOT)
HOST = os.getenv("HOST", "127.0.0.1")
HTTP_PORT = env_port("HTTP_PORT", 18868)
RPC_PORT = env_port("RPC_PORT", 18869)
PORT = HTTP_PORT  # Compatibility with the original framework constructor.
APP_NAME = os.getenv("APP_NAME", "fast-chat-kuaishou")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "demo")
GPT_MODEL = os.getenv("MODEL_NAME", "")
AZURE_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
AZURE_OPENAI_API_BASE = os.getenv("OPENAI_BASE_URL", "")
USE_PROMPT_TEMPLATE = env_bool("USE_PROMPT_TEMPLATE", True)

ENABLE_GRADIO = env_bool("ENABLE_GRADIO")
ENABLE_RPC = env_bool("ENABLE_RPC")
ENABLE_QUERY = env_bool("ENABLE_QUERY")
ENABLE_ES = env_bool("ENABLE_ES")
RPC_BACKEND = os.getenv("RPC_BACKEND", "local")
GRPC_NAME = os.getenv("GRPC_NAME", "")
KESS_SHARD = os.getenv("KESS_SHARD", "s0")
KESS_BIZ_DEF = os.getenv("KESS_BIZ_DEF", "")

_log_dir = Path(os.getenv("LOG_DIR", "data/log"))
LOGGING_DIR = str(_log_dir if _log_dir.is_absolute() else ROOT / _log_dir)
BAD_CASES_JSON_DIR = str(ROOT / "data/json/examples")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "")
EMBEDDING_MODEL_TYPE = os.getenv("EMBEDDING_MODEL_TYPE", "OpenAIEmbeddings")
VEARCH_CONFIG = {
    "master_url": os.getenv("VEARCH_MASTER_URL", ""),
    "router_url": os.getenv("VEARCH_ROUTER_URL", ""),
    "db_name": os.getenv("VEARCH_DB_NAME", ""),
    "space_name": os.getenv("VEARCH_SPACE_NAME", ""),
}
Elasticsearch_Params = json.loads(os.getenv("ES_PARAMS", "{}")) if ENABLE_ES else {}
Elasticsearch_Table = os.getenv("ES_INDEX", "") if ENABLE_ES else ""
if not isinstance(Elasticsearch_Params, dict):
    raise ValueError("ES_PARAMS must be a JSON object")
if ENABLE_ES and (not Elasticsearch_Params.get("hosts") or not Elasticsearch_Table):
    raise ValueError("ENABLE_ES requires ES_PARAMS.hosts and ES_INDEX")
