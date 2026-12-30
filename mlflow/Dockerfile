FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

# PIN THIS: on your host run  `pip show mlflow | grep Version`
# and paste the exact version here. Replace 2.16.2 below.
# TODO (week5): mlflow 2.16.2 is pinned for the server; host client runs
# mlflow 2.17.2 (minor drift, compatible in practice — artifacts load fine).
# sqlalchemy<2.1 is REQUIRED: sqlalchemy 2.1 removed
# FallbackAsyncAdaptedQueuePool that mlflow 2.16.2 imports at startup.
RUN pip install --no-cache-dir mlflow==2.16.2 "sqlalchemy<2.1"

WORKDIR /mlflow
EXPOSE 5000

CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--serve-artifacts", \
     "--artifacts-destination", "/mlflow/artifacts"]