FROM python:3.12-slim
WORKDIR /app
COPY bot/requirements.txt /app/bot/requirements.txt
RUN pip install --no-cache-dir -r /app/bot/requirements.txt
COPY bot/src /app/bot/src
CMD ["python", "-m", "bot.src.main"]
