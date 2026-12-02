import json
from infopilot.tools import dispatch, obs_ok

def test_rejects_big_limit():
    obs = json.loads(dispatch("fetch_feed", '{"url":"https://example.com/f.xml","limit":9999}'))
    assert obs["ok"] is False and "50" in obs["hint"]

def test_rejects_bad_url():
    obs = json.loads(dispatch("fetch_feed", '{"url":"abc"}'))
    assert obs["ok"] is False and "https" in obs["hint"]

def test_unknown_tool():
    obs = json.loads(dispatch("delete_everything", "{}"))
    assert obs["ok"] is False and "fetch_feed" in obs["hint"]

def test_string_number_is_rejected():
    # 模型把 20 写成 "20"：不加 strict=True，这条会红
    obs = json.loads(dispatch("fetch_feed", '{"url":"https://example.com/f.xml","limit":"20"}'))
    assert obs["ok"] is False

def test_obs_truncates_but_stays_json():
    big = json.loads(obs_ok("t", {"blob": "x" * 9000}))
    assert big["truncated"] is True and len(big["text"]) <= 4100