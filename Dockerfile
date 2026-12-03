# One image for the API and the dashboard; docker-compose.yml picks the command.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt requirements-deploy.txt ./
RUN pip install -r requirements-deploy.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .

COPY scripts ./scripts
COPY dashboard ./dashboard
COPY docker ./docker

# data/ and models/ are filled at start-up by scripts/bootstrap.py (dataset
# download, checksum check, training) and should be mounted as volumes.
RUN useradd --create-home --uid 1000 driftwatch \
    && mkdir -p data models \
    && chown -R driftwatch /app/data /app/models
USER driftwatch

EXPOSE 8000 8501
CMD ["sh", "docker/start-api.sh"]
