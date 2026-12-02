import json
import httpx
import pytest
from infopilot.providers.base import ProviderError, Reply, ToolCall, Usage
from infopilot.providers.messages_api import MessagesAPI
from infopilot.providers.openai_compat import OpenAICompat

OAI = {"choices": [{"finish_reason": "tool_calls", "message": {
    "role": "assistant", "content": None,
    "tool_calls": [{"id": "call_a1", "type": "function", "function": {
        "name": "fetch_feed",
        "arguments": "{\"url\":\"https://e.com/f.xml\",\"limit\":20}"}}]}}],
    "usage": {"prompt_tokens": 412, "completion_tokens": 38}}

MSG = {"stop_reason": "tool_use", "content": [
    {"type": "text", "text": "我去抓一下这个源。"},
    {"type": "tool_use", "id": "toolu_a1", "name": "fetch_feed",
     "input": {"url": "https://e.com/f.xml", "limit": 20}}],
    "usage": {"input_tokens": 412, "output_tokens": 38}}


def test_same_semantics_same_reply():
    a = OpenAICompat("http://x", "k", "m")._parse(OAI)
    b = MessagesAPI("http://x", "k", "m")._parse(MSG)
    assert a.tool_calls[0].name == b.tool_calls[0].name == "fetch_feed"
    assert a.tool_calls[0].args == b.tool_calls[0].args == {
        "url": "https://e.com/f.xml", "limit": 20}
    assert (a.usage.input, a.usage.output) == (b.usage.input, b.usage.output) == (412, 38)


def test_tool_message_shape():
    a = OpenAICompat("http://x", "k", "m")
    b = MessagesAPI("http://x", "k", "m")
    call = a._parse(OAI).tool_calls[0]
    assert a.tool_message(call, "20 条") == {
        "role": "tool", "tool_call_id": "call_a1", "content": "20 条"}
    m = b.tool_message(call, "20 条")
    assert m["role"] == "user" and m["content"][0] == {
        "type": "tool_result", "tool_use_id": "call_a1", "content": "20 条"}


def test_as_message_keeps_raw_exact():
    # 回放是「原消息」，不是重新序列化的版本；这才是对的原版测试
    p = OpenAICompat("http://x", "k", "m")
    reply = p._parse(OAI)
    back = p.as_message(reply)
    assert back is reply.raw
    assert back["tool_calls"][0]["function"]["arguments"] == \
        "{\"url\":\"https://e.com/f.xml\",\"limit\":20}"


def test_error_kinds():
    from infopilot.providers._errors import raise_for
    for status, kind in [(401, "auth"), (402, "auth"), (403, "auth"),
                         (429, "rate_limit"), (500, "server"),
                         (400, "bad_response")]:
        with pytest.raises(ProviderError) as e:
            raise_for(httpx.Response(status, text="boom"))
        assert e.value.kind == kind


def test_http_layer_with_mock_transport():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=OAI)

    p = OpenAICompat("https://api.deepseek.com/v1", "sk-test", "deepseek-chat",
                     client=httpx.Client(transport=httpx.MockTransport(handler)))
    p.chat([{"role": "user", "content": "抓一下"}],
           tools=[{"type": "function", "function": {"name": "fetch_feed",
                                                   "parameters": {"type": "object"}}}])
    assert seen["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert seen["body"]["model"] == "deepseek-chat"


def test_messages_body_keeps_conversation():
    """system 抽到顶层，但 user 不能跟着被抽走（否则 messages 为空）。"""
    from infopilot.providers.messages_api import split_system

    system, convo = split_system([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "只回复 OK"},
    ])
    assert system == "S"
    assert convo == [{"role": "user", "content": "只回复 OK"}]


def test_agent_run_accepts_provider_reply(monkeypatch):
    """W3 的 run 与 W4 的 Reply 对接：不需要改循环。"""
    from infopilot import agent

    class FakeProvider:
        name = "fake"

        def __init__(self):
            self.n = 0
            self.seen = []

        def chat(self, msgs, tools=None, timeout=30):
            self.seen.append(list(msgs))
            self.n += 1
            if self.n == 1:
                return Reply(None, [ToolCall("c1", "search_items", {"q": "x", "k": 5})],
                             Usage(10, 2), "tool_calls")
            return Reply("好", [], Usage(5, 1), "stop")

        def tool_message(self, call, obs):
            return {"role": "tool", "tool_call_id": call.id, "content": obs}

        def as_message(self, reply):
            return {"role": "assistant", "content": reply.content}

    monkeypatch.setattr(agent, "dispatch", lambda n, a: '{"ok": true}')
    p = FakeProvider()
    out = agent.run("随便", provider=p)
    assert out.stop_reason == "final"
    assert out.usage == {"in": 15, "out": 3}
    assert p.seen[-1][-1] == {"role": "tool", "tool_call_id": "c1",
                              "content": '{"ok": true}'}