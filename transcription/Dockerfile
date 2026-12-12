FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY transcription/requirements*.txt ./transcription/
# The same image can run on CPU; omit the large CUDA wheels for a CPU-only build.
ARG INSTALL_GPU_LIBS=true
RUN if [ "$INSTALL_GPU_LIBS" = "true" ]; then \
      pip install --no-cache-dir -r transcription/requirements-gpu.txt; \
    else \
      pip install --no-cache-dir -r transcription/requirements.txt; \
    fi
COPY transcription/src ./transcription/src
COPY transcription/run_service.py ./transcription/run_service.py
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3)"
CMD ["python", "transcription/run_service.py", "--host", "0.0.0.0", "--port", "8001"]
