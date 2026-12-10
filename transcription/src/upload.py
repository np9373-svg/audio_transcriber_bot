"""Streaming multipart parser: one file on disk and bounded form overhead."""

from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header

from .pipeline import ServiceError


def invalid(message="Некорректная multipart-форма"):
    return ServiceError(422, "INVALID_REQUEST", message)


class UploadParser:
    def __init__(self, content_type, output, settings):
        media, options = parse_options_header(content_type)
        boundary = options.get(b"boundary", b"")
        if media != b"multipart/form-data" or not boundary or len(boundary) > 200:
            raise invalid()
        self.output, self.settings = output, settings
        self.total = self.size = self.header_size = 0
        self.done = False
        self.seen = set()
        self.language = "ru"
        callbacks = {"on_" + name: getattr(self, name) for name in (
            "part_begin", "header_field", "header_value", "header_end", "headers_finished",
            "part_data", "part_end", "end",
        )}
        self.parser = MultipartParser(boundary, callbacks)

    def part_begin(self):
        self.headers = {}
        self.key = bytearray()
        self.value = bytearray()
        self.field_data = bytearray()
        self.part_name = None

    def header_field(self, data, start, end):
        self.header_size += end - start
        if self.header_size > self.settings.max_multipart_overhead_bytes:
            raise invalid("Слишком большие заголовки формы")
        self.key.extend(data[start:end])

    def header_value(self, data, start, end):
        self.header_size += end - start
        if self.header_size > self.settings.max_multipart_overhead_bytes:
            raise invalid("Слишком большие заголовки формы")
        self.value.extend(data[start:end])

    def header_end(self):
        key = bytes(self.key).lower()
        if key in self.headers:
            raise invalid()
        self.headers[key] = bytes(self.value)
        self.key.clear()
        self.value.clear()

    def headers_finished(self):
        disposition, options = parse_options_header(self.headers.get(b"content-disposition", b""))
        name = options.get(b"name")
        if disposition != b"form-data" or name not in {b"file", b"language"} or name in self.seen:
            raise invalid("Ожидаются один file и необязательный language")
        if (name == b"file") != (b"filename" in options):
            raise invalid("Поле file должно быть файлом, language — строкой")
        if self.headers.get(b"content-transfer-encoding"):
            raise invalid()
        self.part_name = name
        self.seen.add(name)

    def part_data(self, data, start, end):
        if self.part_name == b"file":
            self.size += end - start
            if self.size > self.settings.max_file_bytes:
                raise ServiceError(413, "FILE_TOO_LARGE", "Превышен допустимый размер файла")
            self.output.write(memoryview(data)[start:end])
        else:
            if len(self.field_data) + end - start > 32:
                raise invalid("Слишком длинное значение language")
            self.field_data.extend(data[start:end])

    def part_end(self):
        if self.part_name == b"language":
            if bytes(self.field_data) != b"ru":
                raise ServiceError(422, "UNSUPPORTED_LANGUAGE", "Поддерживается только русский язык (ru)")

    def end(self):
        self.done = True

    def feed(self, chunk):
        # Bound each parser call even if the ASGI server supplies a large chunk.
        for offset in range(0, len(chunk), 65_536):
            part = chunk[offset:offset + 65_536]
            self.total += len(part)
            if self.total > self.settings.max_file_bytes + self.settings.max_multipart_overhead_bytes:
                raise ServiceError(413, "FILE_TOO_LARGE", "Превышен допустимый размер запроса")
            try:
                self.parser.write(part)
            except MultipartParseError as exc:
                raise invalid() from exc
            # At most the current slice can contain file bytes withheld by the parser.
            if self.total - self.size > self.settings.max_multipart_overhead_bytes:
                raise invalid("Превышен допустимый накладной размер формы")

    def finish(self):
        self.parser.finalize()
        if not self.done or b"file" not in self.seen:
            raise invalid("Отсутствует file или форма не завершена")
        if self.size == 0:
            raise ServiceError(400, "EMPTY_FILE", "Передан пустой файл")
