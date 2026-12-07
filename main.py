"""Run with `python main.py` or `uvicorn main:create_app --factory`."""

from src import config
from src.apps.example_chat import ExampleChatApp


def create_app():
    options = {
        "application_name": config.APP_NAME,
        "http_port": config.HTTP_PORT,
        "rpc_port": config.RPC_PORT,
        "workers": 1,
    }
    if config.MODEL_BACKEND == "openai":
        if not all((config.GPT_MODEL, config.AZURE_OPENAI_API_KEY, config.AZURE_OPENAI_API_BASE)):
            raise ValueError("MODEL_BACKEND=openai requires MODEL_NAME, OPENAI_API_KEY and OPENAI_BASE_URL")
        options["model_name"] = config.GPT_MODEL
        options["openai_api_key"] = config.AZURE_OPENAI_API_KEY
    elif config.MODEL_BACKEND != "demo":
        raise ValueError("MODEL_BACKEND must be demo or openai")
    application = ExampleChatApp(**options)
    app = application.build()
    app.state.chat_application = application
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host=config.HOST, port=config.HTTP_PORT)
