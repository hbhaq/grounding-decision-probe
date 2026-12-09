# Built from the lock file; record the image digest (sha256), not a tag, as PROBE_IMAGE_DIGEST.
FROM python:3.13.18-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv
WORKDIR /opt/grounding-decision-probe
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra data
COPY . .
RUN uv sync --frozen --extra data
ENV PATH="/opt/grounding-decision-probe/.venv/bin:$PATH"
ENTRYPOINT ["probe"]
