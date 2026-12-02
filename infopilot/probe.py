import json, os, time
import httpx
from dotenv import load_dotenv

load_dotenv()
BASE = os.environ['BASE_URL'].rstrip("/")
KEY = os.environ['API_KEY']
MODEL = os.environ['MODEL']

body = {
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "你是一个只讲事实的中文编辑。"},
        {"role": "user", "content":"用一句中文（不超过 40 字）概括：今天发布了 Agent 学习路线图。"},
    ]
}

t0 = time.monotonic()
r = httpx.post(
    f"{BASE}/chat/completions",
    headers={"Authorization":f"Bearer {KEY}"},
    json=body,
    timeout=30,
)
elapsed = time.monotonic() - t0

print("=== REQUEST ===")
print(json.dumps(body, ensure_ascii=False, indent=2))
print("=== RESPONSE ===", r.status_code)
try:
    data = r.json()
    print(json.dumps(data, ensure_ascii=False, indent=2))
except ValueError:
    data = None
    print(r.text[:2000])
print(f"=== {elapsed:.2f}s ===")

r.raise_for_status()    # 先打印响应，再决定要不要抛

u = data["usage"]
price_in = float(os.environ["PRICE_IN"])
price_out = float(os.environ["PRICE_OUT"])
cost = (u["prompt_tokens"] * price_in + u["completion_tokens"] * price_out) / 1_000_000
print(f"tokens: {u['prompt_tokens']} in / {u['completion_tokens']} out")
print(f"cost: ￥{cost:.4f}")