import httpx
from ._errors import raise_for     # 3.3 那两个函数抽出来后两家共用
from .base import ProviderError, Reply, ToolCall, Usage

def split_system(msgs):
    # 这家没有 role:system：抽出来放顶层，其余原样
    parts, convo = [], []
    for m in msgs:
        if m.get("role") == "system":
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                parts.extend(b.get("text", "") for b in c
                             if isinstance(b, dict) and b.get("type") == "text")
            # 其余形状（None 等）直接丢掉：system 不能进 messages
        else:
            convo.append(m)
    return ("\n\n".join(parts) or None), convo

class MessagesAPI:
    name = "messages"

    def __init__(self, base_url, api_key, model,
                 max_tokens = 1024, client=None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens            # 这家必填，写死在这里
        self.headers = {"x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json"}
        self.client = client or httpx.Client()

    def _body(self, msgs, tools):
        system, convo = split_system(msgs)
        body = {"model": self.model, "max_tokens": self.max_tokens,
                "messages": convo}
        if system:                           # 没有 system 就别发 None
            body["system"] = system
        if tools:
            body["tools"] = [
                {"name": t["function"]["name"],
                 "description": t["function"].get("description", ""),
                 "input_schema": t["function"]["parameters"]}
                for t in tools]
        return body

    def preview(self, msgs, tools=None):
        return {"method": "POST", "url": f"{self.base_url}/v1/messages",
                "headers": {"x-api-key": "sk-***",
                            "anthropic-version": "2023-06-01"},
                "body": self._body(msgs, tools)}

    def chat(self, msgs, tools=None, timeout=30.0):
        try:
            r = self.client.post(f"{self.base_url}/v1/messages",
                                 json=self._body(msgs, tools),
                                 headers=self.headers, timeout=timeout)
        except httpx.TimeoutException as e:
            raise ProviderError("timeout", str(e)) from e
        except httpx.HTTPError as e:
            raise ProviderError("server", str(e)) from e
        raise_for(r)
        try:
            data = r.json()
        except ValueError as e:
            raise ProviderError("bad_response", "响应不是 JSON") from e
        return self._parse(data)

    def _parse(self, d):
        blocks = d.get("content")
        if not isinstance(blocks, list):
            raise ProviderError("bad_response", "缺少 content 块")
        text, calls = [], []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                text.append(b.get("text") or "")
            elif b.get("type") == "tool_use":
                args = b.get("input") or {}
                if not isinstance(args, dict):
                    raise ProviderError("bad_response", "tool_use.input 不是对象")
                calls.append(ToolCall(str(b.get("id") or ""),
                                      str(b.get("name") or ""), args))
        u = d.get("usage") or {}
        return Reply(content="\n".join(text) or None, tool_calls=calls,
                     usage=Usage(int(u.get("input_tokens", 0)),
                                 int(u.get("output_tokens", 0))),
                     finish_reason=d.get("stop_reason") or "unknown",
                     raw={"role": "assistant",
                          "content": [dict(b) for b in blocks
                                      if isinstance(b, dict)]})

    def as_message(self, reply):
        if reply.raw is not None:
            return reply.raw
        blocks = []
        if reply.content:
            blocks.append({"type": "text", "text": reply.content})
        for c in reply.tool_calls:
            blocks.append({"type": "tool_use", "id": c.id,
                           "name": c.name, "input": c.args})
        return {"role": "assistant", "content": blocks}

    def tool_message(self, call, obs):
        return {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": obs}]}