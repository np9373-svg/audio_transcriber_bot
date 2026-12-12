"""Aggregate valid judge decisions across an entire experiment."""
from langfuse.experiment import Evaluation


def aggregate_scores(*, item_results, total_items, score_names):
    scores = [Evaluation(name="dataset_items", value=total_items, data_type="NUMERIC")]
    complete_items = 0
    decisions = {metric: [] for metric in score_names}
    for item in item_results:
        valid = {}
        for evaluation in item.evaluations:
            if evaluation.value in (0, 1) and isinstance(evaluation.value, (int, float, bool)):
                valid[evaluation.name] = evaluation.value
        complete_items += all(name in valid for name in score_names.values())
        for metric, name in score_names.items():
            if name in valid:
                decisions[metric].append(valid[name])
    for metric, values in decisions.items():
        count = len(values)
        scores.append(Evaluation(name=f"{metric}_evaluated", value=count, data_type="NUMERIC"))
        if count:
            passed = sum(values)
            scores.append(Evaluation(
                name=f"{metric}_percent", value=100 * passed / count, data_type="NUMERIC",
                comment=f"{passed:g}/{count} passed; {total_items - count} missing. Scale: 0–100%.",
                metadata={"passed": passed, "evaluated": count, "total": total_items},
            ))
    scores.append(Evaluation(name="items_with_missing_scores", value=total_items - complete_items,
                             data_type="NUMERIC",
                             comment="Items without both valid judge scores, including generation failures."))
    return scores
