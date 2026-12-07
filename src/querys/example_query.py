"""A small Vearch query example.

The framework keeps the vector-search implementation in :mod:`src.base.query`.
This module only shows the application-specific result mapping and registration
metadata.  It is loaded only when ``ENABLE_QUERY=1``.
"""

from __future__ import annotations

from typing import Any

from src import config
from src.base.query import QueryModule


class ExampleQuery(QueryModule):
    """Turn Vearch documents into the plain text consumed by ``ExampleStore``."""

    def process_query_results(
        self, request_id: str, query_content: str, query_results: list
    ) -> Any:
        # ``result_fields`` asks Vearch for ``content``.  Ignore malformed
        # records so an optional knowledge source cannot break response shape.
        return [
            item["content"]
            for item in query_results
            if isinstance(item, dict)
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ]


def _required_query_settings() -> list[str]:
    """Return names of query settings that are absent from the environment."""

    settings = {}
    if config.EMBEDDING_MODEL_TYPE == "OpenAIEmbeddings":
        settings.update({
            "OPENAI_API_KEY": config.AZURE_OPENAI_API_KEY,
            "OPENAI_BASE_URL": config.AZURE_OPENAI_API_BASE,
        })
    settings.update({
        "EMBEDDING_MODEL_NAME": config.EMBEDDING_MODEL_NAME,
        "VEARCH_MASTER_URL": config.VEARCH_CONFIG.get("master_url"),
        "VEARCH_ROUTER_URL": config.VEARCH_CONFIG.get("router_url"),
        "VEARCH_DB_NAME": config.VEARCH_CONFIG.get("db_name"),
        "VEARCH_SPACE_NAME": config.VEARCH_CONFIG.get("space_name"),
    })
    return [name for name, value in settings.items() if not isinstance(value, str) or not value.strip()]


def register_query(application) -> ExampleQuery:
    """Register the example knowledge module on a ``ChatApplication``.

    Query setup is explicit so a typo in deployment configuration fails with a
    useful message during startup.  Constructing the module does not call the
    embedding or Vearch endpoints; those are used only for a request.
    """

    missing = _required_query_settings()
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(f"ENABLE_QUERY=1 requires: {joined}")

    module = ExampleQuery(
        openai_api_key=config.AZURE_OPENAI_API_KEY,
        embed_type=config.EMBEDDING_MODEL_TYPE,
        embed_model=config.EMBEDDING_MODEL_NAME,
        master_url=config.VEARCH_CONFIG["master_url"],
        router_url=config.VEARCH_CONFIG["router_url"],
        db_name=config.VEARCH_CONFIG["db_name"],
        space_name=config.VEARCH_CONFIG["space_name"],
    )
    application.add_query_module(
        module,
        module_name="example_knowledge",
        variable_name="query_content",
        query_field="content_vector",
        result_fields=["content"],
        top_k=3,
        min_score=0.4,
    )
    return module
