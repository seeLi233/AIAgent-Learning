import json
import httpx
from ._errors import raise_for
from .base import ProviderError, Reply, ToolCall, Usage

class OpenAICompat:
    name = "openai"

    def __init__(self, base_url, api_key, model, client=None):
        self.base_url = base_url.rstrip("/")    # 少一个斜杠 / 多一个 /v1 都是 404
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.client = client or httpx.Client()  # 注入 client：测试换 MockTransport

    def _body(self, msgs, tools):
        body = {"model": self.model, "messages": msgs}
        if tools:
            body["tools"] = tools
        return body

    def preview(self, msgs, tools=None):
        # 干跑：只构造请求，不发。--dry-run 用
        return {"method": "POST", "url": f"{self.base_url}/chat/completions",
                "headers": {"Authorization": "Bearer sk-***"},
                "body": self._body(msgs, tools)}

    def chat(self, msgs, tools=None, timeout=30.0):
        try:
            r = self.client.post(f"{self.base_url}/chat/completions",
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

    def _parse(self, d):             # 纯函数：测试不需要网络
        try:
            choice = d["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError("bad_response", "缺少 choices[0].message") from e
        content = msg.get("content")
        if isinstance(content, list):   # 少数兼容层返回块数组
            content = "".join(p.get("text", "") for p in content
                              if isinstance(p, dict))
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            raw = fn.get("arguments", "{}")
            if isinstance(raw, str):
                try:
                    args = json.loads(raw) if raw.rstrip() else {}
                except json.JSONDecodeError as e:
                    raise ProviderError("bad_response",
                                    f"arguments 不是 JSON：{c.get('id')}") from e
            elif isinstance(raw, dict):
                args = raw
            else:
                raise ProviderError("bad_response", "arguments 类型异常")
            if not isinstance(args, dict):
                raise ProviderError("bad_response", "arguments 不是对象")
            calls.append(ToolCall(str(c.get("id") or ""), 
                                  str(fn.get("name") or ""), args))
        u = d.get("usage") or {}
        return Reply(content=content, tool_calls=calls,
                     usage=Usage(int(u.get("prompt_tokens", 0)), 
                                 int(u.get("completion_tokens", 0))),
            finish_reason=choice.get("finish_reason") or "unknown",
            raw=msg)

    def as_message(self, reply):
        if reply.raw is not None:
            return reply.raw                        # 真跑过的：原样回放，一个字段都不动
        m = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            m["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name,
                              "arguments": json.dumps(c.args, ensure_ascii=False)}}
                for c in reply.tool_calls
            ]
        return m

    def tool_message(self, call, obs):
        return {"role": "tool", "tool_call_id": call.id, "content": obs}
        