import json
import os
import re

import feedparser
import httpx
from dotenv import load_dotenv

load_dotenv()

BASE = os.environ["BASE_URL"].rstrip("/")
KEY = os.environ["API_KEY"]
MODEL = os.environ["MODEL"]
LIMIT = 2  # 调试先 2 条；跑通后改 20

PROMPT = """你是中文编辑。根据下面这条资讯的标题与发布时间，写一句中文事实摘要。

要求：
1. 不超过 40 个字（含标点）。
2. 只使用标题和发布时间里出现的信息，不补充背景、不评价、不推测。
3. 只输出 JSON：{"summary": "..."}

标题：{title}
发布时间：{published}
"""

FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

def call_model(item):
    prompt = PROMPT.replace("{title}", item.get("title") or "").replace(
        "{published}", item.get("published") or ""
    )
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "你是一个只讲事实的中文编辑。"},
            {"role": "user", "content": prompt},
        ],
    }
    r = httpx.post(
        f"{BASE}/chat/completions",
        headers={"Authorization": f"Bearer {KEY}"},
        json=body,
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def parse_summary(text):
    text = FENCE.sub("", text).strip()
    obj = json.loads(text)
    s = str(obj["summary"]).strip()
    if not (0 < len(s) <= 40):
        raise ValueError(f"长度不合规：{len(s)}")
    return s

def summarize(item, call_model):
    for _ in range(2):
        try:
            raw = call_model(item)
            return parse_summary(raw)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, httpx.HTTPError):
            continue
    return "[降级] " + (item.get("title") or "（无标题）")[:35]

def main():
    feed = feedparser.parse(os.environ["FEED_URL"])
    print("status:", getattr(feed, "status", "?"))
    print("entries:", len(feed.entries))
    if feed.bozo:
        print("parse warning:", feed.bozo_exception)

    if not feed.entries:
        raise SystemExit("源返回 0 条：检查 FEED_URL，或换一个源")

    for i, item in enumerate(feed.entries[:LIMIT], 1):
        summary = summarize(item, call_model)
        print(f"{i:02d} {item.get('title') or '（无标题）'}")
        print(f"    摘要：{summary}（{len(summary)} 字）")

if __name__ == "__main__":
    main()