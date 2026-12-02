import os
from dataclasses import dataclass

from .base import Provider
from .messages_api import MessagesAPI
from .openai_compat import OpenAICompat


@dataclass(frozen=True)
class Profile:
    base_url: str
    model: str
    kind: str                           # openai | messages


PROFILES = {
    "deepseek": Profile("https://api.deepseek.com/v1",
                        "deepseek-chat", "openai"),
    "kimi":     Profile("https://api.moonshot.cn/v1",
                        "kimi-k3", "openai"),
    "kimi-messages": Profile("https://api.moonshot.cn/anthropic",
                             "kimi-k3", "messages"),
    "qwen":     Profile("https://dashscope.aliyuncs.com/compatible-mode/v1",
                        "qwen-plus", "openai"),
    "xiaomi":   Profile("https://api.xiaomimimo.com/v1",
                        "mimo-v2.6-flash", "openai"),
    "xiaomi-messages": Profile("https://api.xiaomimimo.com/anthropic",
                               "mimo-v2.6-flash", "messages"),
    "claude":   Profile("https://api.anthropic.com",
                        "claude-sonnet-4-5", "messages"),
    "openai":   Profile("https://api.openai.com/v1",
                        "gpt-4.1-mini", "openai"),
    # 兼容 W1–W3 的 .env：没有 PROVIDER 时，用 BASE_URL + MODEL 走 OpenAI 兼容
    "custom":   Profile("", "", "openai"),
}

REGISTRY = {"openai": OpenAICompat, "messages": MessagesAPI}


def key_names(name: str) -> list[str]:
    """xiaomi-messages 先找自己的 key，再退到 xiaomi 的 key，最后才是旧 API_KEY。"""
    upper = name.upper().replace("-", "_")
    names = [f"API_KEY_{upper}"]
    if name.endswith("-messages"):
        family = name[:-len("-messages")].upper().replace("-", "_")
        names.append(f"API_KEY_{family}")
    names.append("API_KEY")
    return names


def get_provider(name: str | None = None) -> Provider:
    name = (name or os.environ.get("PROVIDER") or "").strip()
    if not name and os.environ.get("BASE_URL"):
        name = "custom"
    profile = PROFILES.get(name)
    if profile is None:
        raise SystemExit(f"未知 PROVIDER：{name or '(空)'}；"
                         f"可选：{', '.join(k for k in PROFILES if k != 'custom')}")
    names = key_names(name)
    key = next((os.environ[n].strip() for n in names if os.environ.get(n, "").strip()), "")
    if not key:
        raise SystemExit(f"缺少 key：{' / '.join(names)}（PROVIDER={name}）")
    if name == "custom":
        base = os.environ.get("BASE_URL", "")
        model = os.environ.get("MODEL", "")
    else:
        base, model = profile.base_url, profile.model
    base = base.rstrip("/")
    if not base or not model:
        raise SystemExit(f"{name} 还需要 BASE_URL 与 MODEL（.env 里补上）")
    p = REGISTRY[profile.kind](base_url=base, api_key=key, model=model)
    p.name = name                        # 日志里能看出是哪一家
    for m in ("chat", "as_message", "tool_message"):
        if not callable(getattr(p, m, None)):
            raise SystemExit(f"{name} 适配器缺方法 {m}")
    return p
