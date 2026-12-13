FROM eclipse-temurin:17-jre AS java

FROM python:3.10-slim-bookworm
COPY --from=java /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk \
    PATH=/opt/java/openjdk/bin:$PATH \
    SPARK_LOCAL_IP=127.0.0.1 \
    PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 procps \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src src
COPY scripts/synapse_features.py scripts/
COPY tests tests
RUN python -m pip install --no-cache-dir -e '.[test]'
CMD ["python", "-m", "pytest"]
