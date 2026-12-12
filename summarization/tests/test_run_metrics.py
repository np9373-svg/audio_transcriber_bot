import unittest
from types import SimpleNamespace
from langfuse.experiment import Evaluation
from summarization.evals.run_metrics import aggregate_scores


class RunMetricsTests(unittest.TestCase):
    def metrics(self, rows, total):
        items = [SimpleNamespace(evaluations=[Evaluation(name=k, value=v) for k, v in row.items()])
                 for row in rows]
        return {s.name: s.value for s in aggregate_scores(
            item_results=items, total_items=total,
            score_names={'completeness': 'c', 'factual_accuracy': 'f'})}

    def test_denominators_exclude_missing_but_keep_false(self):
        m = self.metrics([{'c': 1, 'f': 0}, {'c': 0}, {'f': 1}], total=4)
        self.assertEqual(m['completeness_percent'], 50)
        self.assertEqual(m['factual_accuracy_percent'], 50)
        self.assertEqual(m['completeness_evaluated'], 2)
        self.assertEqual(m['items_with_missing_scores'], 3)

    def test_no_scores_does_not_invent_zero_percent(self):
        m = self.metrics([], total=50)
        self.assertNotIn('completeness_percent', m)
        self.assertEqual(m['completeness_evaluated'], 0)
        self.assertEqual(m['items_with_missing_scores'], 50)
