FROM python:3.12-slim
WORKDIR /app
COPY summarization/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY summarization/src ./src
COPY summarization/evals ./evals
ARG CODE_VERSION=uncommitted
ENV CODE_VERSION=$CODE_VERSION
EXPOSE 8002
CMD ["python", "-m", "src.main", "--config", "/app/configs/service.yaml", "--host", "0.0.0.0", "--port", "8002"]
