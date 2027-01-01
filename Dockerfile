FROM python:3.12-slim

LABEL org.opencontainers.image.title="prefixprobe" \
      org.opencontainers.image.description="Runtime & CI KV/prompt-cache drift auditor for LLM stacks" \
      org.opencontainers.image.source="https://github.com/gorbenborgen-maker/prefixprobe" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.vendor="gorbenborgen-maker"

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin prefixprobe

USER prefixprobe
EXPOSE 8790
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8790/_prefixprobe/health', timeout=2)" || exit 1
ENTRYPOINT ["prefixprobe"]
CMD ["proxy", "--upstream", "http://host.docker.internal:11434", "--host", "0.0.0.0", "--port", "8790"]
