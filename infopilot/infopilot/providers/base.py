from dataclasses import dataclass, field
from typing import Any, Protocol

@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]            # 已经 json.loads 过，不是字符串

@dataclass
class Usage:
    input: int = 0
    output: int = 0

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.input + o.input, self.output + o.output)

@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "unknown"  # 供应商原值；和 Run.stop_reason 不是一回事
    raw: dict[str, Any] | None = None   # 原样回放用；判断逻辑一行都不许读它

class ProviderError(Exception):
    def __init__(self, kind: str, msg: str, retry_after: float = 0.0):
        super().__init__(msg)
        self.kind = kind            # auth / rate_limit / timeout / server / bad_response
        self.retry_after = retry_after

class Provider(Protocol):
    name: str

    def chat(self, msgs: list[dict], tools: list[dict] | None = None,
             timeout: float = 30) -> Reply: ...

    def as_message(self, reply: Reply) -> dict: ...

    def tool_message(self, call: ToolCall, obs: str) -> dict: ...