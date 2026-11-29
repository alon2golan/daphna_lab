import unittest

import numpy as np

from audit_fit import apply_answers, request_lists


class AuditFitTest(unittest.TestCase):
    def test_recheck_lists_use_different_scores_at_equal_cost(self):
        acquired = np.arange(10)
        observed = np.zeros(10, dtype=int)
        observed[1] = 1
        walks = np.zeros((11, 10), dtype=np.int16)
        walks[0, :3] = [12, 8, 2]
        walks[10, :3] = [5, 7, 3]
        requests = request_lists(walks, acquired, observed, np.arange(10)[::-1], [10])
        np.testing.assert_array_equal(requests["signed"], [0])
        np.testing.assert_array_equal(requests["aum"], [9])

    def test_answers_replace_only_rechecked_labels(self):
        observed = np.array([1, 2, 3])
        corrected = apply_answers(observed, [1], [0])
        np.testing.assert_array_equal(corrected, [1, 0, 3])
        np.testing.assert_array_equal(observed, [1, 2, 3])
