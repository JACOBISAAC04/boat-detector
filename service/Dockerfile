FROM python:3.11-slim AS base
# ffmpeg writes the H.264 clips that browsers can play
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only for running the tests: docker build --target test -f service/Dockerfile -t boat-tests .
FROM base AS test
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY . .
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

# The product. It comes last, so a plain docker build makes this one
FROM base
COPY detector detector
COPY service service
COPY models models
USER nobody
EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
