FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --chmod=0644 requirements-ai.txt ./
RUN --mount=type=secret,id=pip_ca \
    if [ -r /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi \
    && pip install --no-cache-dir -r requirements-ai.txt
COPY --chmod=0644 monitor.py ./
COPY --chmod=0755 oi_ai ./oi_ai
COPY --chmod=0755 ops/paper-cycle.sh ./ops/paper-cycle.sh
COPY --chmod=0755 ops/retrain.sh ./ops/retrain.sh
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001:10001
ENTRYPOINT ["python"]
CMD ["-m", "oi_ai.runtime", "--help"]
