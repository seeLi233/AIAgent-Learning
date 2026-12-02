# infopilot

## 运行
cp .env.example .env        # 填 PROVIDER 与 API_KEY_<NAME>
docker compose build app
docker compose run --rm app --goal "总结今天的 AI 新闻"

## 冷启动（2026-12-02）
clone 3.8s · build 94.2s · run 41.5s · exit 0 · image 182MB
Docker 29.9.1 / Windows 11 / python:3.12-slim