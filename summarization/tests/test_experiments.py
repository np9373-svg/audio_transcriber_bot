import asyncio
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import yaml
from pydantic import ValidationError
from summarization.evals.run_experiment import run
from summarization.src.settings import ExperimentConfig, ModelConfig
from summarization.src.schemas import Summary, JudgeResult
from summarization.src.errors import ServiceError


CONFIG_PATH = Path(__file__).parents[1] / 'configs/experiment.yaml'


class FakeDataset:
    def __init__(self):
        self.items = [SimpleNamespace(id=str(i), input={'text': 'Исходник'}, expected_output={'reference_summary': 'Эталон'}) for i in range(2)]
        self.evaluations = []

    def run_experiment(self, **kwargs):
        assert kwargs['max_concurrency'] == 1
        self.kwargs = kwargs
        async def process():
            results = []
            for item in self.items:
                try:
                    output = await kwargs['task'](item=item)
                except Exception:
                    continue
                evaluations = []
                for judge in kwargs['evaluators']:
                    try:
                        evaluation = await judge(input=item.input, output=output, expected_output=item.expected_output)
                        self.evaluations.append(evaluation)
                        evaluations.append(evaluation)
                    except Exception:
                        continue
                results.append(SimpleNamespace(evaluations=evaluations))
            self.run_scores = [score for evaluator in kwargs['run_evaluators']
                               for score in evaluator(item_results=results)]
            return SimpleNamespace(item_results=results, experiment_url='https://example.test/experiment')
        return asyncio.run(process())


class FakeLangfuse:
    def __init__(self, dataset):
        self.dataset = dataset
        self.flushed = False
        self.versions = []

    def get_prompt(self, name, **kwargs):
        self.versions.append(kwargs['version'])
        return SimpleNamespace(version=kwargs['version'])

    def get_dataset(self, name, **kwargs):
        self.snapshot = kwargs['version']
        return self.dataset

    def flush(self):
        self.flushed = True


class Engine:
    bad_generation = False
    bad_completeness = False
    calls = []

    def __init__(self, client, lf, config):
        self.config = config

    async def generate(self, *args, **kwargs):
        self.calls.append('summary')
        if self.bad_generation:
            raise ServiceError(502, 'INVALID_MODEL_RESPONSE', 'Invalid')
        return Summary(key_points=['Тезис'])

    async def call(self, prompt, config, variables, schema):
        self.calls.append(config.score_name)
        if self.bad_completeness and 'completeness' in config.score_name:
            raise ValueError('bad judgment')
        return JudgeResult(score=False, reasoning='Технически валидная отрицательная оценка')


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        Engine.calls = []
        Engine.bad_generation = False
        Engine.bad_completeness = False
        self.dataset = FakeDataset()
        self.lf = FakeLangfuse(self.dataset)

    def execute(self):
        output = io.StringIO()
        with patch('summarization.evals.run_experiment.Summarizer', Engine), redirect_stdout(output):
            status = run(CONFIG_PATH, langfuse=self.lf, client=object())
        self.assertTrue(self.lf.flushed)
        return status, output.getvalue()

    def test_false_scores_are_success_and_order_is_sequential(self):
        status, output = self.execute()
        self.assertEqual(status, 0)
        self.assertTrue(output.startswith('FINISHED\n'))
        self.assertEqual(self.lf.versions, [2, 3, 2])
        self.assertIsNotNone(self.lf.snapshot.tzinfo)
        self.assertEqual(Engine.calls, ['summary', 'judge_completeness_v3', 'judge_factual_accuracy_v4'] * 2)
        self.assertEqual(len(self.dataset.evaluations), 4)
        scores = {s.name: s.value for s in self.dataset.run_scores}
        self.assertEqual(scores['completeness_percent'], 0)
        self.assertEqual(scores['completeness_evaluated'], 2)
        self.assertEqual(scores['items_with_missing_scores'], 0)

    def test_generation_failure_skips_judges(self):
        Engine.bad_generation = True
        status, output = self.execute()
        self.assertEqual(status, 1)
        self.assertTrue(output.startswith('FINISHED_WITH_ERRORS'))
        self.assertEqual(Engine.calls, ['summary', 'summary'])

    def test_judge_failure_does_not_skip_other_judge_or_next_item(self):
        Engine.bad_completeness = True
        status, _ = self.execute()
        self.assertEqual(status, 1)
        self.assertEqual(Engine.calls.count('judge_factual_accuracy_v4'), 2)
        self.assertEqual(len(self.dataset.evaluations), 2)

    def test_async_export_failure_is_reported(self):
        import logging
        def flush():
            self.lf.flushed = True
            logging.getLogger('opentelemetry.exporter.test').error('Export failed')
        self.lf.flush = flush
        status, _ = self.execute()
        self.assertEqual(status, 1)

    def test_configuration_rejects_unpinned_versions_and_reserved_params(self):
        data = yaml.safe_load(CONFIG_PATH.read_text())
        data['dataset_version'] = 'latest'
        with self.assertRaises(ValidationError):
            ExperimentConfig.model_validate(data)
        data['dataset_version'] = '2026-12-11T11:00:00+00:00'
        data['summarizer']['prompt_version'] = 0
        with self.assertRaises(ValidationError):
            ExperimentConfig.model_validate(data)
        with self.assertRaises(ValidationError):
            ModelConfig(prompt_name='test', model='test', model_params={'messages': []})


if __name__ == '__main__':
    unittest.main()
