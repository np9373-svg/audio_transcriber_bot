import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4
import httpx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from pydantic import ValidationError
from summarization.src.main import create_app
from summarization.src.settings import ServiceConfig, ModelConfig
from summarization.src.schemas import Summary, JudgeResult
from summarization.src.summarizer import Summarizer
from summarization.src.errors import ServiceError
from summarization.evals.evaluators import evaluate_completeness, evaluate_factual_accuracy


def config(**kwargs):
    return ServiceConfig(prompt_name="summarization/key-points", prompt_label="production",
                         model="test-model", model_params={}, **kwargs)


class Prompt:
    version = 2
    prompt = "{{text}}"
    config = {"temperature": 1}

    def compile(self, **kwargs):
        return str(kwargs)


class HttpContractTests(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(generate=AsyncMock(return_value=Summary(key_points=["Тезис"])))
        self.context = TestClient(create_app(config(max_text_chars=10), self.engine))
        self.client = self.context.__enter__()
        self.headers = {"X-Request-ID": str(uuid4())}

    def tearDown(self):
        self.context.__exit__(None, None, None)

    def test_success_and_request_id(self):
        r = self.client.post('/v1/summaries', headers=self.headers, json={"text": "Пример"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"request_id": self.headers['X-Request-ID'], "key_points": ["Тезис"]})

    def test_input_rejections_do_not_call_model(self):
        cases = [({}, {"text": "ok"}, "INVALID_REQUEST"),
                 ({"X-Request-ID": "bad"}, {"text": "ok"}, "INVALID_REQUEST"),
                 (self.headers, {}, "INVALID_REQUEST"),
                 (self.headers, {"text": 123}, "INVALID_REQUEST"),
                 (self.headers, {"text": "ok", "extra": True}, "INVALID_REQUEST"),
                 (self.headers, {"text": " \n "}, "EMPTY_TEXT"),
                 (self.headers, {"text": "x" * 11}, "TEXT_TOO_LONG")]
        for headers, body, code in cases:
            with self.subTest(code=code, body=body):
                r = self.client.post('/v1/summaries', headers=headers, json=body)
                self.assertEqual(r.status_code, 422)
                self.assertEqual(r.json()['error']['code'], code)
                self.assertEqual(r.json()['request_id'], headers.get('X-Request-ID') if headers == self.headers else None)
        self.engine.generate.assert_not_awaited()

    def test_content_type_and_invalid_json(self):
        r = self.client.post('/v1/summaries', headers=self.headers, content='{}')
        self.assertEqual(r.status_code, 415)
        for body in ['{', 'null', '[]', '{"text":null}']:
            r = self.client.post('/v1/summaries', headers={**self.headers, 'Content-Type': 'application/json'}, content=body)
            self.assertEqual(r.status_code, 422)
        self.engine.generate.assert_not_awaited()

    def test_openapi_documents_inputs_and_responses(self):
        schema = self.client.get('/openapi.json').json()
        operation = schema['paths']['/v1/summaries']['post']
        body = operation['requestBody']
        self.assertTrue(body['required'])
        self.assertEqual(body['content']['application/json']['schema']['$ref'], '#/components/schemas/SummaryRequest')
        header = next(p for p in operation['parameters'] if p['name'] == 'X-Request-ID')
        self.assertEqual(header['in'], 'header')
        self.assertTrue(header['required'])
        self.assertEqual(header['schema']['format'], 'uuid')
        definitions = schema['components']['schemas']
        self.assertEqual(definitions['SummaryRequest']['required'], ['text'])
        self.assertFalse(definitions['SummaryRequest']['additionalProperties'])
        self.assertIn('examples', definitions['SummaryRequest']['properties']['text'])
        self.assertEqual(set(definitions['SummaryResponse']['required']), {'request_id', 'key_points'})
        for status in ['415', '422', '500', '502', '503', '504']:
            self.assertEqual(operation['responses'][status]['content']['application/json']['schema']['$ref'], '#/components/schemas/ErrorResponse')
        self.assertEqual(self.client.get('/docs').status_code, 200)
        self.engine.generate.assert_not_awaited()

    def test_undecodable_json_keeps_error_contract(self):
        response = self.client.post('/v1/summaries', headers={**self.headers, 'Content-Type': 'application/json'}, content=b'\xff')
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()['request_id'], self.headers['X-Request-ID'])
        self.assertEqual(response.json()['error']['code'], 'INVALID_REQUEST')
        self.engine.generate.assert_not_awaited()

    def test_duplicate_uuid_headers(self):
        r = self.client.post('/v1/summaries', headers=[('X-Request-ID', str(uuid4())), ('X-Request-ID', str(uuid4()))], json={'text': 'ok'})
        self.assertEqual(r.status_code, 422)
        self.assertIsNone(r.json()['request_id'])

    def test_provider_failure_logs_cause_without_secret(self):
        cause = RuntimeError('sensitive raw data and key')
        error = ServiceError(503, 'PROVIDER_UNAVAILABLE', 'Провайдер генерации недоступен')
        error.__cause__ = cause
        self.engine.generate.side_effect = error
        with self.assertLogs('summarization.src.main', level='WARNING') as logs:
            response = self.client.post('/v1/summaries', headers=self.headers, json={'text': 'ok'})
        self.assertEqual(response.status_code, 503)
        output = '\n'.join(logs.output)
        self.assertIn(self.headers['X-Request-ID'], output)
        self.assertIn('PROVIDER_UNAVAILABLE', output)
        self.assertIn('ServiceError -> RuntimeError', output)
        self.assertNotIn('sensitive', output)
        self.assertNotIn('sensitive', response.text)

    def test_safe_errors(self):
        for error, status, code in [(TimeoutError(), 504, 'PROCESSING_TIMEOUT'),
                                   (ServiceError(503, 'PROMPT_UNAVAILABLE', 'Промпт недоступен'), 503, 'PROMPT_UNAVAILABLE'),
                                   (RuntimeError('sensitive raw data'), 500, 'INTERNAL_ERROR')]:
            self.engine.generate.side_effect = error
            r = self.client.post('/v1/summaries', headers=self.headers, json={'text': 'ok'})
            self.assertEqual(r.status_code, status)
            self.assertEqual(r.json()['error']['code'], code)
            self.assertNotIn('sensitive', r.text)


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    async def make_engine(self, handler):
        self.client = AsyncOpenAI(api_key='test', max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        self.addAsyncCleanup(self.client.close)
        return Summarizer(self.client, None, config())

    @staticmethod
    def response(content='{"key_points":[" - Первый ","2. Второй"]}', **choice):
        return httpx.Response(200, json={"id": "response-test", "object": "chat.completion", "created": 0,
            "model": "actual-model", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": content}, **choice}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}})

    async def test_structured_outputs_and_empty_params_override(self):
        import json
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return self.response()
        engine = await self.make_engine(handler)
        result = await engine.generate('Текст', prompt=Prompt())
        self.assertEqual(result.key_points, ['Первый', 'Второй'])
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]['response_format']['type'], 'json_schema')
        self.assertNotIn('temperature', requests[0])

    async def test_bad_outputs_and_refusals(self):
        responses = [self.response('{"key_points":[]}'), self.response('{"key_points":[" "]}'),
                     self.response('invalid json'), self.response('{"key_points":[123]}'),
                     self.response(finish_reason='length'), self.response(message={'role': 'assistant', 'content': None, 'refusal': 'No'})]
        for response in responses:
            engine = await self.make_engine(lambda request: response)
            with self.assertRaises(ServiceError) as caught:
                await engine.generate('Текст', prompt=Prompt())
            self.assertEqual(caught.exception.code, 'INVALID_MODEL_RESPONSE')

    async def test_provider_errors_not_retried(self):
        count = 0
        def handler(request):
            nonlocal count
            count += 1
            return httpx.Response(429, json={'error': {'message': 'secret upstream text'}})
        engine = await self.make_engine(handler)
        with self.assertRaises(ServiceError) as caught:
            await engine.generate('Текст', prompt=Prompt())
        self.assertEqual(caught.exception.code, 'PROVIDER_UNAVAILABLE')
        self.assertEqual(count, 1)

    async def test_timeout_cancels_call(self):
        canceled = False
        async def handler(request):
            nonlocal canceled
            try:
                await asyncio.sleep(10)
            finally:
                canceled = True
        engine = await self.make_engine(handler)
        engine.config = config(timeout_seconds=0.01)
        with self.assertRaises(TimeoutError):
            await engine.generate('Текст', prompt=Prompt())
        self.assertTrue(canceled)

    async def test_trace_failure_preserves_result(self):
        engine = await self.make_engine(lambda request: self.response())
        class BrokenTelemetry:
            def start_as_current_observation(self, **kwargs):
                raise RuntimeError('Trace transport failed')
        engine.langfuse = BrokenTelemetry()
        result = await engine.generate('Текст', prompt=Prompt())
        self.assertTrue(result.key_points)

    async def test_missing_prompt_is_separate_error(self):
        engine = await self.make_engine(lambda request: self.fail('Model must not be called'))
        class Offline:
            def get_prompt(self, *args, **kwargs):
                raise RuntimeError()
            def start_as_current_observation(self, **kwargs):
                raise RuntimeError()
        engine.langfuse = Offline()
        with self.assertRaises(ServiceError) as caught:
            await engine.generate('Текст')
        self.assertEqual(caught.exception.code, 'PROMPT_UNAVAILABLE')

    async def test_judge_data_isolation(self):
        engine = SimpleNamespace(config=config(), call=AsyncMock(return_value=JudgeResult(score=True, reasoning='Верно')))
        await evaluate_completeness(engine, config(), Prompt(), reference_summary='Эталон', key_points=['Тезис'])
        variables = engine.call.call_args.args[2]
        self.assertEqual(variables, {'reference_summary': 'Эталон', 'output': '- Тезис'})
        await evaluate_factual_accuracy(engine, config(), Prompt(), source_text='Исходник', key_points=['Тезис'])
        self.assertEqual(engine.call.call_args.args[2], {'source_text': 'Исходник', 'output': '- Тезис'})
        with self.assertRaises(ValidationError):
            JudgeResult(score='false', reasoning='Неверный тип')


class EnvironmentTests(unittest.TestCase):
    def test_lowercase_credentials_and_uppercase_precedence(self):
        import os
        from summarization.src.settings import openai_options
        with patch('summarization.src.settings.load_environment'), patch.dict(os.environ, {
                'openai_api_key': 'test-lower-key', 'openai_api_base_url': 'https://proxy.example/v1'}, clear=True):
            options = openai_options()
            self.assertEqual(options['api_key'], 'test-lower-key')
            self.assertEqual(options['base_url'], 'https://proxy.example/v1')
            self.assertEqual(options['max_retries'], 0)
            os.environ['OPENAI_API_KEY'] = 'test-upper-key'
            self.assertEqual(openai_options()['api_key'], 'test-upper-key')


if __name__ == '__main__':
    unittest.main()
