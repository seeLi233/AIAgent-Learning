import httpx
from .base import ProviderError

def error_text(r: httpx.Response) -> str:
    return (r.text or "")[:300]             # 错误体可能很长，截断

def retry_after(r: httpx.Response) -> float:
    try:
        return min(float(r.headers.get("Retry-After", "")), 10.0)   # 封顶 10 秒
    except (TypeError, ValueError):
        return 0.0          # 没带，或 HTTP-date

def raise_for(r: httpx.Response) -> None:
    code = r.status_code
    if code in (401, 402, 403):
        raise ProviderError("auth", error_text(r))      # 没带，或 HTTP-date
    if code == 429:
        raise ProviderError("rate_limit", error_text(r), retry_after(r))
    if code >= 500:
        raise ProviderError("server", error_text(r), retry_after(r))
    if code != 200:
        raise ProviderError("bad_response", error_text(r))