FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_LLM=false

WORKDIR /app

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser

COPY requirements-api.txt requirements-ui.txt /app/
RUN pip install --no-cache-dir -r /app/requirements-api.txt -r /app/requirements-ui.txt

COPY --chown=appuser:appuser src /app/src
COPY --chown=appuser:appuser data /app/data
COPY --chown=appuser:appuser start.sh /app/start.sh

RUN chmod +x /app/start.sh && mkdir -p /app/chroma_db && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501
CMD ["/app/start.sh"]
