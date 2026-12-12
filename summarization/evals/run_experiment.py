"""Sequential, one-shot Langfuse experiment; no local result files."""
import argparse
import asyncio
import logging
from datetime import datetime
from uuid import uuid4
from langfuse.experiment import Evaluation
try:
    from ..src.settings import ROOT, ExperimentConfig, ServiceConfig, load_config, openai_options, code_version
    from ..src.langfuse_client import make_langfuse, load_prompt
    from ..src.summarizer import Summarizer
except ImportError:  # /app: python -m evals.run_experiment
    from src.settings import ROOT, ExperimentConfig, ServiceConfig, load_config, openai_options, code_version
    from src.langfuse_client import make_langfuse, load_prompt
    from src.summarizer import Summarizer
from .evaluators import evaluate_completeness, evaluate_factual_accuracy
from .run_metrics import aggregate_scores

logger = logging.getLogger(__name__)


class ErrorTracker(logging.Handler):
    """SDK exporters log asynchronous failures instead of raising from flush()."""
    def __init__(self):
        super().__init__(logging.ERROR)
        self.failed = False

    def emit(self, record):
        self.failed = True


def run(config_path, *, langfuse=None, client=None):
    failed = False
    result = None
    run_name = "preparation"
    tracker = ErrorTracker()
    tracked_loggers = [logging.getLogger(name) for name in ("langfuse", "opentelemetry", "summarization.src.langfuse_client", "src.langfuse_client")]
    for log in tracked_loggers:
        log.addHandler(tracker)
    owned_langfuse = langfuse is None
    try:
        config = load_config(config_path, ExperimentConfig)
        run_name = config.run_name
        langfuse = langfuse or make_langfuse()
        if client is None:
            openai_options()  # Validate access configuration before loading/processing data.
        participants = [config.summarizer, config.completeness, config.factual_accuracy]
        # Only preparation uses this loop; generation runs in the SDK's single loop.
        async def prepare():
            prompts = []
            for participant in participants:
                prompt = await load_prompt(langfuse, participant)
                if prompt.version != participant.prompt_version:
                    raise ValueError("Prompt version mismatch")
                prompts.append(prompt)
            return prompts
        prompts = asyncio.run(prepare())
        dataset = langfuse.get_dataset(config.dataset_name,
                    version=datetime.fromisoformat(config.dataset_version.replace("Z", "+00:00")))
        if not dataset.items:
            raise ValueError("Dataset snapshot is empty")
        engine_config = ServiceConfig(**config.summarizer.model_dump(exclude={"prompt_version"}),
                                      prompt_label="production", timeout_seconds=config.timeout_seconds)
        engine = Summarizer(client, langfuse, engine_config)
        current_item = None

        def report(stage, exc):
            nonlocal failed
            failed = True
            reason = getattr(exc, "code", type(exc).__name__)
            logger.error("run=%s item=%s stage=%s reason=%s", run_name, current_item, stage, reason)
            return RuntimeError(f"{stage}: {reason}")

        async def task(*, item, **kwargs):
            nonlocal current_item
            current_item = item.id
            try:
                text = item.input.get("text") if isinstance(item.input, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Missing source text")
                return (await engine.generate(text, prompt=prompts[0], mode="experiment")).model_dump()
            except Exception as exc:
                raise report("summarization", exc) from None

        async def completeness(*, output, expected_output=None, **kwargs):
            try:
                reference = expected_output.get("reference_summary") if isinstance(expected_output, dict) else None
                judgment = await evaluate_completeness(engine, config.completeness, prompts[1],
                                reference_summary=reference, key_points=output["key_points"])
                return Evaluation(name=config.completeness.score_name, value=int(judgment.score),
                                  comment=judgment.reasoning, data_type="BOOLEAN",
                                  metadata={"prompt_version": config.completeness.prompt_version})
            except Exception as exc:
                raise report("completeness", exc) from None

        async def factual_accuracy(*, input, output, **kwargs):
            try:
                judgment = await evaluate_factual_accuracy(engine, config.factual_accuracy, prompts[2],
                                source_text=input.get("text"), key_points=output["key_points"])
                return Evaluation(name=config.factual_accuracy.score_name, value=int(judgment.score),
                                  comment=judgment.reasoning, data_type="BOOLEAN",
                                  metadata={"prompt_version": config.factual_accuracy.prompt_version})
            except Exception as exc:
                raise report("factual_accuracy", exc) from None

        def run_metrics(*, item_results, **kwargs):
            return aggregate_scores(item_results=item_results, total_items=len(dataset.items),
                                    score_names={"completeness": config.completeness.score_name,
                                                 "factual_accuracy": config.factual_accuracy.score_name})

        # A unique name ensures every invocation is a new run, even for the same config.
        result = dataset.run_experiment(name=run_name, run_name=f"{run_name}-{uuid4().hex}",
                    task=task, evaluators=[completeness, factual_accuracy],
                    run_evaluators=[run_metrics], max_concurrency=1,
                    metadata={"config": config.model_dump(), "code_version": code_version(), "mode": "experiment"})
        if len(result.item_results) != len(dataset.items):
            failed = True
    except Exception as exc:
        failed = True
        logger.error("run=%s stage=preparation_or_execution reason=%s", run_name, getattr(exc, "code", type(exc).__name__))
    finally:
        if langfuse is not None:
            try:
                langfuse.flush()
                if owned_langfuse:
                    langfuse.shutdown()
            except Exception as exc:
                failed = True
                logger.error("run=%s stage=langfuse_flush reason=%s", run_name, type(exc).__name__)
        failed = failed or tracker.failed
        for log in tracked_loggers:
            log.removeHandler(tracker)
    print("FINISHED_WITH_ERRORS" if failed else "FINISHED")
    if result is not None and result.experiment_url:
        print(result.experiment_url)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description="Кодовый эксперимент суммаризации")
    parser.add_argument("--config", default=str(ROOT / "configs/experiment.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    return run(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
