FROM ghcr.io/astral-sh/uv:0.12.10@sha256:2bb3ebca0a796a155094a27773d290c4b074572e6107f171d88d086682fd2500 AS uv
FROM python:3.12.16-bookworm@sha256:d1f53c761efb83cc3c238a8ee02e85384c7482f2b282fcbc817e5a38e3d55cd7

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    P0_CONTAINER=1

WORKDIR /workspace
COPY .python-version pyproject.toml uv.lock README.md ./
COPY src/autonomy_at_scale/ src/autonomy_at_scale/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked

COPY Makefile ./
COPY tests/ tests/
RUN mkdir outputs

CMD ["bash"]
