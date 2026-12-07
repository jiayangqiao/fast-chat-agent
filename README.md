# fast-chat-kuaishou

从 TelSale 的 `src/base` 20 个 Python 文件提炼的通用对话框架，保留基础抽象和生命周期，按 `FastChat-master_kuaishou` 的目录分层编写新的聊天示例。未复制原项目的业务流程、客户字段、知识库数据、业务提示词、内部地址、鉴权信息或业务 RPC 协议。

默认使用本地确定性 Demo 模型，启动后即可通过 HTTP 体验 `Store → Think → Reply → Evaluate → 结果处理`，无需外部模型、知识库或快手运行环境。

## 快速开始

使用 Python 3.10 或 3.11，在本项目目录执行：

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

也可以运行 `PYTHON=.venv/bin/python ./start.sh`。配置通过环境变量读取；如需修改默认值，先 `cp .env.example .env`。已有系统环境变量优先于 `.env`。

默认地址为 `http://127.0.0.1:18868`，交互接口文档位于 `/docs`。

```bash
curl http://127.0.0.1:18868/health
curl -X POST http://127.0.0.1:18868/chat \
  -H 'content-type: application/json' \
  -d '{"request_id":"demo-1","messages":[{"role":"user","content":"你好"}],"state":{}}'
```

响应示例：

```json
{
  "request_id": "demo-1",
  "answer": "我收到了你的消息：“你好”。",
  "stage": "chat",
  "state": {"stage": "chat", "turn_count": 1},
  "evaluation": {"is_valid": true, "reason": "回复非空"}
}
```

## HTTP 约定

- `GET /health` 返回 `{"status":"ok"}`，不调用模型。
- `POST /chat` 接收 `request_id`、`messages` 和 `state`。省略 `request_id` 时自动生成 UUID；显式传入时必须非空，且不能含框架分隔符 `^`。
- `messages` 是 `role` / `content` 对象列表，`role` 可为 `user` 或 `assistant`。空列表（或省略）返回欢迎语；非空列表最后一项必须为内容非空的 `user` 消息。
- `state` 只包含示例阶段 `greeting` / `chat` 和非负整数 `turn_count`，默认是欢迎阶段、0 轮。每次有消息的请求计为一轮。
- 非法请求返回 HTTP 422，推理异常返回 HTTP 500 和可用于查日志的 `request_id`。
- 示例接口返回完整 JSON，不提供 HTTP 流式输出。基础 `PrivateModel` 保留流式扩展接口。

客户端在下一轮请求中传入完整历史（包括上一轮的助手回复）和上次响应的 `state`。服务器为每次请求建立独立 `Store`，不按 `request_id` 保存会话；`request_id` 用于追踪请求。

```json
{
  "request_id": "demo-2",
  "messages": [
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "我收到了你的消息：“你好”。"},
    {"role": "user", "content": "你能做什么？"}
  ],
  "state": {"stage": "chat", "turn_count": 1}
}
```

Demo 的意图识别、回复和评估均为本地确定性逻辑；评估仅演示非空回复检查，不代表真实质量评分。聊天历史及模块输入、输出会写入本地 JSON Lines 日志，默认路径为 `data/log/fastchat.log`，可通过 `LOG_DIR` 修改。

`POST /log` 按时间区间和文本筛选日志；`query_contents` 中的所有文本都需匹配。时间使用服务进程的本地时间，可用 `YYYY-MM-DD` 或 `YYYY-MM-DD HH:MM:SS`。

```bash
curl -X POST http://127.0.0.1:18868/log \
  -H 'content-type: application/json' \
  -d '{"time_zone":["2026-12-07","2026-12-08"],"query_contents":["demo-1"]}'
```

返回 `{"data":{...},"fast_chat_code":"log","num":...}`，不使用远端 pickle 反序列化。示例 `/chat` 与 `/log` 未实现鉴权，默认仅监听本机；对外部署时应在接入层配置认证和日志访问权限。

## 目录与扩展方式

```text
main.py                     # FastAPI 工厂与启动入口
src/
  config.py                 # 环境变量配置
  base/                     # 基础抽象、生命周期与通用适配器
  apps/example_chat.py      # 生命周期编排
  stores/example_store.py   # 每次请求的历史、阶段与示例状态
  thinks/example_think.py   # 通用意图识别示例
  replys/example_reply.py   # 欢迎 / 聊天阶段回复
  evaluates/example_evaluate.py
  https/example_chat.py     # HTTP 模型、校验及结果封装
  privates/demo_model.py    # 无网络依赖的 Demo 模型
  fronts/                   # 可选 Gradio 界面
  rpcs/                     # 通用 proto、生成代码及 RPC 适配器
  querys/                   # 可选 Embedding / Vearch 查询示例
tests/                      # 默认路径与扩展回归测试
requirements*.txt           # 核心、开发和各可选组件依赖
```

继承 `ChatApplication`，在 `initialize()` 中注册模块并实现示例中的生命周期钩子。业务状态放入自定义 `Store`，模块实例只保存配置。`ThinkModule`、`ReplyModule`、`EvaluateModule` 定义提示词和输出解析，`QueryModule` 定义查询结果映射；`HttpInterface`、`FrontInterface`、`RpcInterface` 负责传输适配。

直接调用同一生命周期：

```python
import asyncio
from main import create_app
from src.https.example_chat import ChatRequest

app = create_app()
application = app.state.chat_application
request = ChatRequest(messages=[{"role": "user", "content": "你好"}]).model_dump()
result = asyncio.run(application.request_preprocess(
    request_id=request["request_id"], request_inputs=request
))
print(result)
```

`build()` 幂等构建 FastAPI；使用 `TestClient` 上下文或 Uvicorn 启停时，框架会管理 RPC 等服务的启动和关闭。`run()` 是直接启动入口，也可以 `uvicorn main:create_app --factory` 启动 HTTP。启用 RPC 时每个服务实例使用独立端口，示例采用单进程。

## 可选组件

安装对应依赖后，通过开关显式启用。所有服务地址和凭据都由环境变量提供，默认不开启下列扩展。

| 能力 | 依赖文件 | 启用方式 |
| --- | --- | --- |
| Gradio 文本聊天 | `requirements-ui.txt` | `ENABLE_GRADIO=1`，访问 `/ui` |
| 本地 gRPC | `requirements-rpc.txt` | `ENABLE_RPC=1`、`RPC_BACKEND=local` |
| KESS gRPC | `requirements-kuaishou.txt` | `ENABLE_RPC=1`、`RPC_BACKEND=kess` |
| Embedding / Vearch | `requirements-query.txt` | `ENABLE_QUERY=1` 并配置查询服务 |
| Elasticsearch 日志 | `requirements-es.txt` | `ENABLE_ES=1`、`ES_PARAMS`、`ES_INDEX` |

### Gradio

```bash
.venv/bin/pip install -r requirements-ui.txt
ENABLE_GRADIO=1 .venv/bin/python main.py
```

界面使用独立浏览器会话状态；“清空对话”同时清空历史和阶段。文本聊天无需 PyAudio；基础音频扩展只在实际调用时导入音频依赖。

### gRPC / KESS

```bash
.venv/bin/pip install -r requirements-rpc.txt
ENABLE_RPC=1 RPC_BACKEND=local .venv/bin/python main.py
```

本地服务使用 `HOST` 和 `RPC_PORT`（默认 18869），协议为 `fast_chat_kuaishou.ExampleChatService/Chat`。请求包含消息列表和类型化 `ChatState`；响应包含类型化 `Evaluation`。通用生成代码随项目提供，修改 `src/rpcs/chat.proto` 后重新生成：

```bash
.venv/bin/python -m src.rpcs.generate_proto
```

客户端示例：

```python
import grpc
from src.rpcs import chat_pb2, chat_pb2_grpc

with grpc.insecure_channel("127.0.0.1:18869") as channel:
    stub = chat_pb2_grpc.ExampleChatServiceStub(channel)
    response = stub.Chat(chat_pb2.ChatRequest(
        request_id="rpc-demo-1",
        messages=[chat_pb2.ChatMessage(role="user", content="你好")],
    ), timeout=10)
    print(response.answer, response.state)
```

KESS 仅用于已具备内部 SDK 和服务注册环境的部署。通过所在环境的受信任包源安装 `requirements-kuaishou.txt`，提供 `GRPC_NAME`、`KESS_BIZ_DEF` 和需要的 `KESS_SHARD`；项目不内置包源、服务名或内部地址。本地 gRPC 无需 KESS。

### 外部模型与知识库

`MODEL_BACKEND=openai` 使用 OpenAI 兼容接口，需要 `MODEL_NAME`、`OPENAI_API_KEY` 和 `OPENAI_BASE_URL`。自有模型可继承 `PrivateModel` 实现 `inference(request_id, prompt)`，按需覆盖 `stream_inference`。

查询扩展需要 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`EMBEDDING_MODEL_NAME`，以及 `.env.example` 中的四个 `VEARCH_*` 值。示例要求已有 Vearch space 包含 `content_vector` 向量字段和 `content` 文本字段，向量维度与 Embedding 模型一致；默认取 top 3、最低分 0.4。字段和筛选配置见 `src/querys/example_query.py`。框架不自动建库或导入文档；配置缺失时启动会明确报错。

以上配置针对默认的 `OpenAIEmbeddings`。基础层还保留 `HuggingFaceEmbeddings` 接口，需自行安装对应模型依赖并准备模型文件；该路径不要求 OpenAI 凭据。

开启查询后结果参与 Reply 输入。Demo 模型用于验证流程；实际知识问答效果需接入外部模型并调整提示词、检索阈值和评估逻辑。

### Elasticsearch

`requirements-es.txt` 使用 Elasticsearch 7.x 客户端。`ES_PARAMS` 为客户端参数 JSON，例如本地环境的 `{"hosts":["http://127.0.0.1:9200"]}`；索引名从 `ES_INDEX` 读取。启用后注册 `/es_log`，请求字段与 `/log` 相同。实际 ES、Vearch、外部模型和 KESS 的可用性取决于部署环境，测试使用模拟服务验证适配行为。

## Docker

镜像基于公开的 `python:3.10-slim`，默认仅安装核心依赖：

```bash
docker build -t fast-chat-kuaishou .
docker run --rm -p 18868:18868 -e HOST=0.0.0.0 fast-chat-kuaishou
```

需要额外组件时在构建过程中安装对应可选依赖文件，并在运行时注入环境变量；`.env`、虚拟环境和本地日志不会复制到镜像。

## 验证

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m compileall -q src main.py tests
.venv/bin/python -m pytest -q
```

默认环境会跳过未安装的 Gradio / gRPC 测试。要运行这些测试：

```bash
.venv/bin/pip install -r requirements-ui.txt -r requirements-rpc.txt -r requirements-query.txt -r requirements-es.txt
.venv/bin/python -m pytest -q
```

测试覆盖离线推理、HTTP 契约、多轮状态、并发隔离、JSON 日志、冷启动、可选依赖隔离，以及本地 UI / RPC 和模拟查询。核心与可选依赖分别固定兼容版本，以保留原框架的 LangChain API；依赖升级应重新运行回归测试。

本次在 macOS arm64、Python 3.10.19 验证：核心环境 39 项通过、2 项可选测试跳过；扩展环境 41 项全部通过；`compileall` 和实际 HTTP 进程启动、健康检查、聊天、关闭均通过。KESS、外部模型、Vearch、Elasticsearch 真实服务及 Docker 构建未联调。

核心环境依赖检查通过。扩展环境的 `uv pip check` 对 gRPC 1.59.2 的 wheel 平台标签报出两项警告：wheel 元数据标记 x86_64，但实际二进制同时包含 arm64，已通过本机 proto 生成和 gRPC 调用测试。保留该版本用于现有 SDK 兼容；在其他平台部署时仍需使用对应平台的可安装构建。
