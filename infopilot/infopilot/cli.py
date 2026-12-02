"""cli.py · 参数解析与 main 都在 agent.py；这里只保留入口别名。"""
from .agent import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
