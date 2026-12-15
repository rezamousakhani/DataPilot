# syntax=docker/dockerfile:1

# One image serves both processes. The API is the default command; the web
# service overrides it in docker-compose.yml. Each container runs exactly one
# process, matching the single-worker assumption the backend documents.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install the package and its pinned dependencies first for better caching.
# The frontend is not part of the wheel, so the source tree is copied too.
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --upgrade pip && python -m pip install .

COPY frontend ./frontend
COPY samples ./samples
COPY .streamlit ./.streamlit

# Datasets are stored under the container's temporary directory and expire by
# the normal session TTL; nothing needs a persistent volume for a demo.
EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "datapilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
