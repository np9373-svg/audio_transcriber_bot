#!/usr/bin/env python3
"""Send a local file to the running transcription HTTP service, without Docker."""

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID, uuid4

import httpx


def main():
    parser = argparse.ArgumentParser(description="Отправить локальное аудио сервису транскрибации")
    parser.add_argument("file", type=Path, help="Путь к файлу OGG/Opus, MP3 или M4A/AAC")
    parser.add_argument("--url", default="http://127.0.0.1:8001", help="Адрес сервиса")
    parser.add_argument("--request-id", type=UUID, default=None)
    parser.add_argument("--timeout", type=float, default=360, help="HTTP-таймаут в секундах")
    parser.add_argument("--output", type=Path, help="Сохранить JSON-ответ в файл")
    args = parser.parse_args()
    if not args.file.is_file():
        parser.error(f"Файл не найден: {args.file}")
    if args.timeout <= 0:
        parser.error("--timeout должен быть положительным")
    request_id = str(args.request_id or uuid4())
    try:
        with args.file.open("rb") as audio, httpx.Client(timeout=args.timeout) as client:
            # httpx reads the open file in chunks; do not use read_bytes().
            response = client.post(
                args.url.rstrip("/") + "/v1/transcriptions",
                headers={"X-Request-ID": request_id},
                files={"file": (args.file.name, audio, "application/octet-stream")},
                data={"language": "ru"},
            )
        payload = response.json()
        rendered = json.dumps(payload, ensure_ascii=False, indent=2)
        print(rendered)
        if args.output:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        if response.status_code != 200:
            print(f"HTTP {response.status_code}; request_id={request_id}", file=sys.stderr)
            return 1
        return 0
    except (OSError, httpx.HTTPError, ValueError) as exc:
        print(f"Ошибка запроса {request_id}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
