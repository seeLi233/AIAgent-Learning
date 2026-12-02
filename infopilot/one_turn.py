import json
from datetime import datetime, timezone

from tools import BASE_DIR, SCHEMAS, apply_tool_calls, chat, sys_msg, tool_calls_of, user_msg

LOG_PATH = BASE_DIR / "logs" / "runs.jsonl"

def _log(rec: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

def one_turn(goal: str, *, run_id: str | None = None) -> tuple[str, list[dict], str]:
    run_id = run_id or datetime.now(timezone.utc).strftime("r-%Y%m%dT%H%M%S%f")
    msgs = [sys_msg("你是只讲事实的助理。工具返回什么，就说什么。"), user_msg(goal)]

    resp = chat(msgs, tools=SCHEMAS)
    msg = resp["choices"][0]["message"]
    if not tool_calls_of(msg):              # ① 没挑动作 = 一圈结束
        _log({"run": run_id, "step": 1, "stop": "final",
              "chars": len(msg.get("content") or "")})
        return msg.get("content") or "", msgs + [msgs], "final"
    
    apply_tool_calls(msgs, msg)             # ② 原样入账 + 逐条回填，一次调用
    for m in msgs:
        if m["role"] != "tool":
            continue
        obs = json.loads(m["content"])
        _log({"run": run_id, "step": 1, "tool": obs.get("tool"),
              "call_id": m["tool_call_id"], "ok": obs.get("ok"),
              "chars": len(m["content"])})

    resp2 = chat(msgs, tools=SCHEMAS)
    final = resp2["choices"][0]["message"]
    msgs.append(final)                               # ③ 第二轮也落账，哪怕它又要工具
    if tool_calls_of(final):                         # ④ 不装死：把「还想转」说出来
        _log({"run": run_id, "step": 2, "stop": "tool_calls_again"})
        return final.get("content") or "", msgs, "tool_calls_again"

    _log({"run": run_id, "step": 2, "stop": "final",
          "chars": len(final.get("content") or ""), "usage": resp2.get("usage")})
    return final.get("content") or "", msgs, "final"

if __name__ == "__main__":
    text, history, stop = one_turn("看看今天的评测文章，顺手记一条笔记")
    print(text, "|", stop)
    for m in history:
        print(" ", m["role"], m.get("tool_call_id") or "")