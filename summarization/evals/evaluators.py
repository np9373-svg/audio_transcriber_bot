"""Independent judges: each receives only the data allowed by its contract."""
import asyncio
try:
    from ..src.schemas import JudgeResult, Summary
except ImportError:  # /app: python -m evals.run_experiment
    from src.schemas import JudgeResult, Summary


def as_bullets(summary):
    summary = Summary.model_validate(summary)
    return "\n".join("- " + point for point in summary.key_points)


async def evaluate_completeness(engine, config, prompt, *, reference_summary, key_points):
    if not isinstance(reference_summary, str) or not reference_summary.strip():
        raise ValueError("Missing reference summary")
    async with asyncio.timeout(engine.config.timeout_seconds):
        return await engine.call(prompt, config, {"reference_summary": reference_summary,
                                                 "output": as_bullets({"key_points": key_points})}, JudgeResult)


async def evaluate_factual_accuracy(engine, config, prompt, *, source_text, key_points):
    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError("Missing source text")
    async with asyncio.timeout(engine.config.timeout_seconds):
        return await engine.call(prompt, config, {"source_text": source_text,
                                                 "output": as_bullets({"key_points": key_points})}, JudgeResult)
