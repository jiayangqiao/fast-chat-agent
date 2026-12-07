"""Generate package-aware protobuf modules with the pinned grpcio-tools."""

from pathlib import Path


def main():
    try:
        from grpc_tools import protoc
    except ImportError as exc:
        raise RuntimeError("Install requirements-rpc.txt before generating protobuf modules.") from exc
    root = Path(__file__).resolve().parents[2]
    return protoc.main([
        "grpc_tools.protoc",
        f"-I{root}",
        f"--python_out={root}",
        f"--grpc_python_out={root}",
        str(root / "src" / "rpcs" / "chat.proto"),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
