"""agent.py · 第 3 周产物：把一圈变成循环，再装四道闸。

离线跑（不联网、不花钱，五个出口）：
    python -m agent --stub final
    python -m agent --stub repeat
    python -m agent --stub max
    python -m agent --stub fail
    python -m agent --stub slow --budget 0.5

真跑：
    python -m agent --goal "总结今天的 AI 新闻"
"""
import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from types import SimpleNamespace
from uuid import uuid4

# W2 的东西，一行不改：唯一对外的口子就是 chat() 和 dispatch()
from .tools import (BASE_DIR, SCHEMAS, chat, dispatch, obs_err, sys_msg,
                    user_msg)
from .providers import PROFILES, get_provider, key_names
from .providers.base import ProviderError

SYSTEM = "你是只讲事实的助理。工具返回什么，就说什么。"
MAX_STEPS, BUDGET_S, CALL_S, MAX_FAILS = 5, 120.0, 30.0, 2
CODE = {"final": 0, "tool_failed": 2, "max_steps": 6, "timeout": 6, "repeat": 6}


@dataclass
class Run:
    answer: str | None
    stop_reason: str                # final / max_steps / timeout / repeat / tool_failed
    goal: str = ""
    step: int = 0
    elapsed: float = 0.0
    usage: dict = field(default_factory=lambda: {"in": 0, "out": 0})
    trace: list = field(default_factory=list)


def as_reply(resp: dict) -> SimpleNamespace:
    """接口原始 dict → 循环要的三件套：content / tool_calls / usage。
    形状转换只在这一处；换供应商时改这里，循环一行不动（W4 会把它搬进 providers/）。
    """
    msg = resp["choices"][0]["message"]
    calls = [SimpleNamespace(id=c["id"], name=c["function"]["name"],
                             args=c["function"]["arguments"])
             for c in (msg.get("tool_calls") or [])]
    u = resp.get("usage") or {}
    return SimpleNamespace(
        content=msg.get("content"),
        tool_calls=calls,
        usage={"in": u.get("prompt_tokens", 0),
               "out": u.get("completion_tokens", 0)},
        as_message=lambda: msg,      # 原样入账：assistant 那条本来就是 dict
    )


def normalize(reply):
    """W2 的 chat 返回原始 dict；W4 的 provider 返回 Reply。两种都收。"""
    return as_reply(reply) if isinstance(reply, dict) else reply


def usage_of(reply) -> tuple[int, int]:
    u = reply.usage
    if isinstance(u, dict):
        return int(u.get("in", 0)), int(u.get("out", 0))
    return int(u.input), int(u.output)


def append_tool(msgs, call, obs, provider=None) -> None:
    """回填一条 tool 结果：形状由 provider 决定，循环不碰协议。"""
    if provider is not None:
        msgs.append(provider.tool_message(call, obs))
    else:
        msgs.append({"role": "tool", "tool_call_id": call.id, "content": obs})


def message_of(reply, provider=None) -> dict:
    """assistant 落账：provider 负责形状；W2 的 SimpleNamespace 自带 as_message。"""
    if provider is not None:
        return provider.as_message(reply)
    return reply.as_message()


def canonical(raw) -> str:
    """同一组参数必须撞成同一个字符串，否则重复闸永远不响。"""
    try:
        obj = raw if isinstance(raw, dict) else json.loads(raw)
        return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return str(raw).strip()


def is_error(obs) -> bool:
    try:
        return json.loads(obs).get("ok") is False
    except (json.JSONDecodeError, TypeError):
        return True                  # 连 JSON 都不是，按失败算


def last_text(msgs) -> str:
    """倒着找第一条有文字的 assistant 消息：带 tool_calls 的那条通常是空的。"""
    for m in reversed(msgs):
        if m["role"] == "assistant" and (m.get("content") or "").strip():
            return m["content"].strip()
    return ""


def fill_rest(calls, done, msgs, why, provider=None) -> None:
    """停手那一圈，没执行的 call 也得各回一条 tool 消息，否则下次请求 400。"""
    for c in calls:
        if c.id not in done:
            obs = obs_err(c.name, f"未执行（{why}）",
                          "整轮已停：如需继续请重跑，或把目标拆小")
            append_tool(msgs, c, obs, provider)


def run(goal, max_steps=MAX_STEPS, budget=BUDGET_S, chat_fn=None,
        provider=None, timeout=CALL_S) -> Run:
    call = provider.chat if provider is not None else (chat_fn or chat)
    msgs = [sys_msg(SYSTEM), user_msg(goal)]
    seen, fails, t0 = set(), 0, time.monotonic()
    out = Run(None, "max_steps", goal)      # 默认值 = 循环自然走完

    for step in range(1, max_steps + 1):    # ① 上限写在第一行
        out.step = step
        if time.monotonic() - t0 > budget:
            out.stop_reason = "timeout"
            break
        left = max(1.0, budget - (time.monotonic() - t0))
        try:
            reply = normalize(call(msgs, tools=SCHEMAS, timeout=min(timeout, left)))
        except Exception as e:              # 模型/网络侧失败
            out.trace.append({"step": step, "tool": "(provider)",
                              "err": type(e).__name__,
                              "kind": getattr(e, "kind", "")})
            out.stop_reason = "tool_failed"
            break

        tin, tout = usage_of(reply)
        out.usage["in"] += tin
        out.usage["out"] += tout
        msgs.append(message_of(reply, provider))     # ② 先落账，再动手
        if not reply.tool_calls:            # ③ 不挑动作 = 想清楚了
            out.answer, out.stop_reason = reply.content, "final"
            break

        stop, done = None, set()
        for call_ in reply.tool_calls:      # 一次可能回来好几个
            key = (call_.name, canonical(call_.args))
            if key in seen:                 # ④ 同工具同参：打转
                stop = "repeat"
                out.trace.append({"step": step, "tool": call_.name,
                                  "note": "repeat"})
                break
            seen.add(key)
            t1 = time.monotonic()
            obs = dispatch(call_.name, call_.args)   # W2 的函数，原样用
            done.add(call_.id)
            bad = is_error(obs)
            fails = fails + 1 if bad else 0          # ⑤ 连续，不累计
            append_tool(msgs, call_, obs, provider)
            out.trace.append({"step": step, "tool": call_.name,
                              "args": key[1][:120],
                              "ms": int((time.monotonic() - t1) * 1000),
                              "ok": not bad, "chars": len(obs)})
            if fails >= MAX_FAILS:
                stop = "tool_failed"
                break
            if time.monotonic() - t0 > budget:       # 别等下一圈才发现
                stop = "timeout"
                break

        if stop:
            fill_rest(reply.tool_calls, done, msgs, stop, provider)
            out.stop_reason = stop
            break

    out.elapsed = round(time.monotonic() - t0, 2)
    out.answer = out.answer or last_text(msgs)   # 被闸拦下时，给最后一次 content
    return out


# ---------- 收尾：探活、退出码、runs.jsonl、CLI ----------
def preflight(chat_fn=None, provider=None) -> None:
    """启动时花几个 token 确认 key 能用；失败就不进循环。"""
    fn = chat_fn or chat
    who = (f"PROVIDER={provider.name}, BASE_URL={provider.base_url}, "
           f"MODEL={provider.model}") if provider else "旧模式（BASE_URL/MODEL）"
    try:
        fn([{"role": "user", "content": "hi"}], tools=None, timeout=10)
    except ProviderError as e:
        if e.kind == "auth":
            names = " / ".join(key_names(provider.name)) if provider else "API_KEY"
            die(f"认证失败（{who}）：检查 .env 的 {names} 与 BASE_URL", code=3)
        die(f"模型不可用（{e.kind}，{who}）：{str(e)[:120]}", code=3)
    except Exception as e:
        msg = str(e)
        if msg[:3] in ("401", "402", "403"):
            die(f"认证失败（{who}）：检查 .env 的 key 与 BASE_URL", code=3)
        die(f"模型不可用（{who}）：{msg[:120]}；检查 MODEL、BASE_URL 与网络", code=3)


def die(msg: str, code: int) -> None:
    print(msg, file=sys.stderr)          # 终端只有这一行
    sys.exit(code)


def write_jsonl(out: Run, path=BASE_DIR / "logs" / "runs.jsonl") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now().astimezone().isoformat(timespec="seconds"),
           "run_id": f"{datetime.now():%Y%m%dT%H%M%S}-{uuid4().hex[:4]}",
           **asdict(out)}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="agent")
    ap.add_argument("--goal", nargs="?", default="总结今天的 AI 新闻",
                    metavar="TEXT",
                    help="目标；空串会被拒绝（PowerShell 下写 --goal=\"\"）")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--budget", type=float, default=BUDGET_S)
    ap.add_argument("--timeout", type=float, default=CALL_S,
                    help="单次调用的超时（秒）")
    ap.add_argument("--provider", choices=sorted(PROFILES),
                    help="覆盖 .env 的 PROVIDER：deepseek / kimi / xiaomi / …")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印请求，不发送、不花钱")
    ap.add_argument("--dump-request", action="store_true",
                    help="发送前打印请求（key 打码）")
    ap.add_argument("--stub", choices=["final", "repeat", "max", "slow", "fail"],
                    help="离线剧本：不联网、不花钱，用来造五个出口")
    return ap


def main(argv=None) -> int:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")              # 先读 .env，再取 provider
    a = build_parser().parse_args(argv)
    if a.goal is None or not a.goal.strip():
        die('缺少 --goal：例如 --goal "总结今天的 AI 新闻"；'
            'PowerShell 里空串要写成 --goal=""', code=2)

    provider = None
    chat_fn = None
    if a.stub:                                  # 不花钱的路径：不探活、不联网
        from stub_provider import get
        chat_fn = get(a.stub).chat
    else:
        try:
            provider = get_provider(a.provider)
        except SystemExit as e:
            die(str(e), code=3)
        chat_fn = provider.chat
        if a.dry_run or a.dump_request:
            plan = provider.preview([sys_msg(SYSTEM), user_msg(a.goal)],
                                    tools=SCHEMAS)
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            if a.dry_run:
                return 0
        preflight(provider.chat, provider)                # 第 0 步：key 不通就 die(3)
    try:
        out = run(a.goal, a.max_steps, a.budget, chat_fn=chat_fn,
                  provider=provider, timeout=a.timeout)
    except KeyboardInterrupt:
        return 130                              # Ctrl-C 的惯例码，别伪装成 1
    try:
        write_jsonl(out)                        # 先落盘：打印失败，记录也在
    except OSError as e:                        # 容器里目录没权限，别把答案也弄丢
        print(f"[warn] 日志没写成：{e}", file=sys.stderr)
    print(out.answer or "（模型没有给出最终答复）", flush=True)
    print(f"[{out.stop_reason}] step={out.step} {out.elapsed}s "
          f"{out.usage['in']}+{out.usage['out']} tok", file=sys.stderr)
    return CODE.get(out.stop_reason, 1)


if __name__ == "__main__":
    raise SystemExit(main())
