"""tools.py · 第 2 周唯一的产物：三个工具 + 一道关卡。

手测：
    python tools.py --help
    python tools.py --schemas
    python tools.py search_items q=评测 k=3
    python tools.py fetch_feed url=https://example.com/feed.xml limit=5
    python tools.py save_note title=标题 body=正文 idem_key=run-001
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable
from urllib.parse import urlsplit

import os

import feedparser
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# ---------- ⓪ 常量与路径：只在这里出现一次 ----------
MAX_OBS_CHARS = 4000
FEED_TIMEOUT = 10.0
BASE_DIR = Path(__file__).resolve().parent.parent   # 项目根：.env / data / logs 都在这
DATA_DIR = BASE_DIR / "data"
ITEMS_PATH = DATA_DIR / "items.json"
NOTES_PATH = DATA_DIR / "notes.jsonl"

# ---------- ① 参数模型：模型给的东西先进这里 ----------
class FetchFeedArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(description="以 https:// 开头的完整 feed 地址")
    limit: Annotated[int, Field(ge=1, le=50, description="最多返回几条， 1-50，默认 20")] = 20

    @field_validator("url")
    @classmethod
    def _must_be_https(cls, v: str) -> str:
        parts = urlsplit(v)
        if parts.scheme != "https":
            raise ValueError("url 必须以 https:// 开头")
        if not parts.netloc:
            raise ValueError("url 里缺少域名")
        return v

class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: str = Field(min_length=1, max_length=60, description="标题关键词，越短越容易命中")
    k: Annotated[int, Field(ge=1, le=10, description="最多返回几条候选，1-10，默认 5")] = 5

class SaveNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=120, description="笔记标题，一行")
    body: str = Field(min_length=1, max_length=2000, description="笔记正文，纯文本")
    idem_key: str = Field(min_length=8, max_length=64,
                          description="幂等键：同一次意图的固定标记，重试时原样再传")

# ---------- ② 三个实现：真正干活的部分 ----------
def fetch_feed(url: str, limit: int = 20) -> dict:
    resp = httpx.get(url, timeout=FEED_TIMEOUT, follow_redirects=True,
                     headers={"User-Agent": "infopilot/0.1 (week2 hand-rolled agent)"})
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)
    if not parsed.entries:
        if parsed.version:
            raise ValueError("源返回 0 条")
        raise ValueError("这个地址不像 RSS/Atom（解析不出 feed 版本），先确认 feed 地址")
    entries = parsed.entries[:limit]
    return {
        "count": len(entries),
        "items": [
            {"title": e.get("title", ""), "link": e.get("link", ""),
             "published": e.get("published", "")}
            for e in entries
        ],
    }

def search_items(q: str, k: int = 5) -> dict:
    if not ITEMS_PATH.exists():
        raise FileNotFoundError(f"{ITEMS_PATH} 不存在：先跑 W1 的 feed.py 存 20 条")
    items = json.loads(ITEMS_PATH.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("data/items.json 应该是数组（W1 的 feed.py 存下来的格式）")
    hits = [it for it in items if q.casefold() in str(it.get("title", "")).casefold()][:k]
    return {"count": len(hits), "items": hits}

def save_note(title: str, body: str, idem_key: str) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(idem_key.encode("utf-8")).hexdigest()[:16]
    if NOTES_PATH.exists():
        for line in NOTES_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                seen = json.loads(line)
            except json.JSONDecodeError:
                continue          # 坏行跳过，不让一行脏数据堵死写入
            if seen.get("key") == key:
                return {"saved": False, "reason": "duplicate idem_key", "key": key}
    record = {"key": key, "title": title, "body": body,
              "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with NOTES_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"saved":True, "key": key}

# ---------- ③ observation 的两种形状 ----------
def obs_err(tool: str, error: str, hint: str, retryable: bool = False) -> str:
    return json.dumps({"ok":False, "tool": tool or "?", "error": error,
                       "hint": hint[:300], "retryable": retryable}, ensure_ascii=False)

def obs_ok(tool: str, data) -> str:
    body = json.dumps(data, ensure_ascii=False)
    if len(body) <= MAX_OBS_CHARS:
        return json.dumps({"ok":True, "tool": tool, "truncated": False, "data": data},
                          ensure_ascii=False)
    return json.dumps({"ok":True, "tool": tool, "truncated":True, "chars": len(body),
                       "data": None,
                       "text": body[:MAX_OBS_CHARS]
                                + f"\n...（以下为前 {MAX_OBS_CHARS} 字符，共 {len(body)} 字符）"},
                                ensure_ascii=False)

# ---------- ④ 注册表 + dispatcher ----------
REGISTRY: dict[str, tuple[Callable, type[BaseModel]]] = {
    "fetch_feed": (fetch_feed, FetchFeedArgs),
    "search_items": (search_items, SearchArgs),
    "save_note": (save_note, SaveNoteArgs),
}

def brief(err: ValidationError) -> str:
    first = err.errors()[0]
    where = ".".join(str(p) for p in first["loc"]) or "(根)"
    return f"{where}: {first['msg']}"

def dispatch(name: str, raw_args: str | dict) -> str:
    entry = REGISTRY.get(name)
    if entry is None:
        return obs_err(name, f"没有这个工具：{name}", "可用：" + "、".join(REGISTRY))
    fn, Model = entry
    raw = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
    try:
        args = Model.model_validate_json(raw, strict=True)
    except ValidationError as exc:
        return obs_err(name, "参数不合法", brief(exc), retryable=True)
    try:
        data = fn(**args.model_dump())
    except Exception as exc: # 工具这一层要把所有异常变成 observation
        return obs_err(name, type(exc).__name__, str(exc), retryable=True)
    try:
        return obs_ok(name, data)
    except TypeError as exc:  # 工具返回了 JSON 序列化不了的东西，也不能让循环断
        return obs_err(name, "返回值不可序列化", str(exc), retryable=False)

# ---------- ⑤ schema：从参数模型生成，不再两头手抄 ----------
TOOL_DESC = {
    "fetch_feed": "抓取一个 RSS/Atom 源，返回标题、链接、发布时间。只用于你已确认存在的地址；不确定时先用 search_items 找。",
    "search_items": "在本地已抓取的资讯标题里做子串匹配，返回候选条目。用于不知道确切地址、先找线索的场景。",
    "save_note": "把一条笔记追加到本地文件。必须有幂等键；同一次意图重试时原样再传同一个键。",
}

def _strip_titles(node, parent_key=None):
    if isinstance(node, dict):
        # properties / $defs 这一层的键是「参数名」「模型名」，不能当注解删掉
        if parent_key in {"properties", "$defs", "definitions", "patternProperties"}:
            for value in node.values():
                _strip_titles(value)
            return node
        node.pop("title", None)
        for name, value in node.items():
            _strip_titles(value, name)
    elif isinstance(node, list):
        for value in node:
            _strip_titles(value)
    return node

def tool_schema(name: str, Model: type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOL_DESC[name],
            "parameters": _strip_titles(Model.model_json_schema()),
        }
    }

SCHEMAS = [tool_schema(name, Model) for name, (_, Model) in REGISTRY.items()]

# ---------- ⑥ 命令行入口：只手测，不进 S4 ----------
def _coerce(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text

# ---------- ⑥ 4.1 的线：消息构造 + 配对 + 发请求 ----------
def sys_msg(text: str) -> dict:
    return {"role": "system", "content": text}

def user_msg(text: str) -> dict:
    return {"role": "user", "content": text}

def tool_calls_of(msg: dict) -> list[dict]:
    return msg.get("tool_calls") or []

def tool_msg(call: dict, obs: str) -> dict:
    return {"role": "tool", "tool_call_id": call["id"], "content": obs}

def apply_tool_calls(msgs: list[dict], assistant: dict) -> list[dict]:
    """规则 1 / 2 / 3 都在这四行里；别在 one_turn.py 里手拼。"""
    msgs.append(assistant)                      # ① 原样入账：content 可能是 None
    for call in tool_calls_of(assistant):       # ② 一条 call 一条 tool，一个不落
        msgs.append(tool_msg(call, dispatch(call["function"]["name"],
                                            call["function"]["arguments"])))
    return msgs

def chat(msgs, tools=None, *, tool_choice=None, timeout: float = 30.0) -> dict:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")              # 按文件位置找，不靠 cwd
    base = os.environ["BASE_URL"].rstrip("/")
    body = {"model": os.environ["MODEL"], "messages": msgs}
    if tools:
        body["tools"] = tools
    if tool_choice:
        body["tool_choice"] = tool_choice       # 只给实验用，别进业务代码
    r = httpx.post(f"{base}/chat/completions", json=body,
                   headers={"Authorization": f"Bearer {os.environ['API_KEY']}"},
                   timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} {r.text[:300]}")  # 原文保留
    return r.json()

def main(argv: list[str]) -> int:
    if not argv or argv[0] in {"-h", "--help"}:
        print("用法：python tools.py <工具名> k=v ...")
        print("      python tools.py --schemas")
        print("可用工具：" + "、".join(REGISTRY))
        return 0
    if argv[0] == "--schemas":
        print(json.dumps(SCHEMAS, ensure_ascii=False, indent=2))
        return 0
    name, *pairs = argv
    try:
        args = {k: _coerce(v) for k, v in (p.split("=", 1) for p in pairs)}
    except ValueError:
        print("参数要写成 k=v, 例如 limit=5")
        return 2
    obs = dispatch(name, json.dumps(args, ensure_ascii=False))
    result = json.loads(obs)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))