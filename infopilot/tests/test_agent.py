"""test_agent.py · 四条测试，零网络、零 key、零 data 依赖。

跑法（不是 python test_agent.py）：
    python -m pytest -q
"""
import json
from types import SimpleNamespace

from infopilot import agent
import pytest


def reply(content=None, calls=None):
    """造一条**接口形状**的响应，和 tools.chat() 返回的一样。"""
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.name, "arguments": c.args}}
                             for c in calls]
    return {"choices": [{"message": msg}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


def call(i, args='{"q":"x","k":5}'):
    return SimpleNamespace(id=f"call_{i}", name="search_items", args=args)


def scripted(seq, seen):
    box = list(seq)

    def _chat(msgs, tools=None, timeout=30):
        seen.append(msgs)
        return box.pop(0) if box else reply("剧本演完了")

    return _chat


def ok_dispatch(name, args):
    return '{"ok": true, "tool": "%s", "data": {}}' % name


def test_stops_at_max_steps(monkeypatch):
    # 每次参数都不同，否则第 2 步就先撞重复闸，测不到步数闸
    monkeypatch.setattr(agent, "dispatch", ok_dispatch)      # 不碰真工具与真文件
    seq = [reply(calls=[call(i, json.dumps({"q": f"x{i}", "k": 5}))])
           for i in range(8)]
    monkeypatch.setattr(agent, "chat", scripted(seq, []))
    out = agent.run("随便", max_steps=5)
    assert out.step == 5
    assert out.stop_reason == "max_steps"


def test_repeat_gate_stops_before_dispatch(monkeypatch):
    hits = []
    # 注意：agent 里是 from tools import dispatch，所以要打在 agent 命名空间上
    monkeypatch.setattr(agent, "dispatch",
                        lambda n, a: hits.append(n) or '{"ok": true}')
    same = reply(calls=[call(1)])
    monkeypatch.setattr(agent, "chat", scripted([same, same], []))
    out = agent.run("随便")
    assert out.stop_reason == "repeat"
    assert len(hits) == 1          # 第二次根本没进 dispatch


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 50.0
        return self.t


def test_timeout_uses_monotonic(monkeypatch):
    monkeypatch.setattr(agent, "dispatch", ok_dispatch)
    monkeypatch.setattr(agent.time, "monotonic", Clock())
    monkeypatch.setattr(agent, "chat",
                        scripted([reply(calls=[call(1)]),
                                  reply(calls=[call(2)])], []))
    out = agent.run("随便", budget=120.0)
    assert out.stop_reason == "timeout"
    assert out.step <= 2


@pytest.mark.parametrize("seq,expect", [
    ([reply(calls=[call(1)]),
      reply(calls=[call(2, '{"q":"y","k":5}')]),
      reply("好")], "final"),
    ([reply(calls=[call(1)])] * 9, "repeat"),
])
def test_ledger_pairs_every_call(monkeypatch, seq, expect):
    monkeypatch.setattr(agent, "dispatch", ok_dispatch)
    seen = []
    monkeypatch.setattr(agent, "chat", scripted(seq, seen))
    out = agent.run("随便")
    msgs = seen[-1]                # run() 内是原地 append，最后一份就是全账本
    asked = {c["id"] for m in msgs if m["role"] == "assistant"
             for c in (m.get("tool_calls") or [])}
    answered = {m["tool_call_id"] for m in msgs if m["role"] == "tool"}
    assert out.stop_reason == expect
    assert asked == answered, "有 call 没回填，下一次请求必 400"
