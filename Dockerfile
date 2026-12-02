# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder

ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src

# To use a CUDA-specific PyTorch wheel, pass the index URL from the official
# PyTorch selector. The Compose GPU profile only exposes host devices; it does
# not choose or install a CUDA-compatible PyTorch build for you.
ARG INSTALL_EXTRAS="train,dev"
ARG TORCH_INDEX_URL=""
RUN python -m pip install --upgrade pip \
    && if [ -n "$TORCH_INDEX_URL" ]; then \
         python -m pip install --index-url "$TORCH_INDEX_URL" torch torchvision; \
       fi \
    && python -m pip install --no-cache-dir ".[${INSTALL_EXTRAS}]"

FROM python:3.11-slim AS runtime

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/workspace/src

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /workspace/data /workspace/artifacts /workspace/outputs \
    && chown -R app:app /workspace

WORKDIR /workspace
COPY --from=builder /opt/venv /opt/venv
USER app

# This image is a development/training environment. Compose supplies a
# long-running workspace; override the command with a training/evaluation
# script as those entry points are implemented.
CMD ["python", "--version"]
