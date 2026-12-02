import os
from dotenv import load_dotenv
load_dotenv(".env")
from infopilot.providers import get_provider, key_names
for n in ("kimi", "xiaomi", "xiaomi-messages"):
    try:
        p = get_provider(n)
    except SystemExit as e:
        print(n, "ERR", e); continue
    names = key_names(n)
    which = next((x for x in names if os.environ.get(x, "").strip()), None)
    val = os.environ.get(which, "")
    print(f"{n:16} base={p.base_url:45} model={p.model:16} key={which}({len(val)},{val[:3]}…)")
