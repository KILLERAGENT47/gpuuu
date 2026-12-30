FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd -r -u 1000 -m gpuuu && mkdir -p /data && chown gpuuu:gpuuu /data
COPY server.py worker.py index.html ./

ENV GPUUU_HOST=0.0.0.0 \
    COLAB_CHAT_PORT=8765 \
    GPUUU_DATA_DIR=/data \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

USER gpuuu
VOLUME ["/data"]
EXPOSE 8765
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz', timeout=3)" || exit 1

CMD ["python3", "server.py"]
