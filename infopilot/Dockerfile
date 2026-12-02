FROM python:3.12-slim               

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home app
RUN mkdir -p /app/logs && chown app:app /app/logs
COPY --chown=app:app . .

USER app
ENTRYPOINT ["python", "-m", "infopilot.agent"]