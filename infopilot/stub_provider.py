"""stub_provider.py · 离线剧本：不联网、不花钱，专门用来造五个出口。

用法：
    python -m agent --stub final
    python -m agent --stub repeat
    python -m agent --stub max
    python -m agent --stub fail
    python -m agent --stub slow --budget 0.5

它返回的是**接口形状的原始 dict**（和 tools.chat() 一样），
所以 agent.as_reply() 那条转换路径也会一起被验证到。
"""
import time

_n = {"i": 0}


def _call(name, args, tin=12, tout=3):
    _n["i"] += 1
    return {"choices": [{"message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": f"call_{_n['i']}", "type": "function",
                        "function": {"name": name, "arguments": args}}]}}],
        "usage": {"prompt_tokens": tin, "completion_tokens": tout}}


def _final(text, tin=120, tout=32):
    return {"choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": tin, "completion_tokens": tout}}


PRESETS = {
    # 一步收敛
    "final": lambda: [_final("今天的 AI 新闻共 5 条，重要的是模型发布与安全实践。")],
    # 同一个动作反复说 → 重复闸
    "repeat": lambda: [_call("search_items", '{"q":"MCP","k":5}') for _ in range(6)],
    # 每次换个说法 → 步数闸
    "max": lambda: [_call("search_items", '{"q":"MCP-%d","k":5}' % i) for i in range(6)],
    # 每轮都慢 0.4 秒 → 配合 --budget 造时间闸
    "slow": lambda: [_call("search_items", '{"q":"slow-%d","k":5}' % i) for i in range(6)],
    # 一直调一个必然失败的地址（每次参数不同，否则先撞重复闸）→ 失败闸
    "fail": lambda: [_call("fetch_feed", '{"url":"http://127.0.0.1:9/%d"}' % i)
                     for i in range(6)],
}


class Stub:
    name = "stub"

    def __init__(self, box, delay=0.0):
        self.box = box
        self.delay = delay

    def chat(self, msgs, tools=None, timeout=30):
        if self.delay:
            time.sleep(self.delay)
        return self.box.pop(0) if self.box else _final("剧本演完了", 0, 0)


def get(name: str) -> Stub:
    return Stub(PRESETS[name](), delay=0.4 if name == "slow" else 0.0)
