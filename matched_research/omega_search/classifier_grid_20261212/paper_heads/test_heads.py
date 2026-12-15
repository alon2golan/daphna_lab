import unittest
import numpy as np

from heads import Task, classify, unit


class HeadsTest(unittest.TestCase):
    def test_direct(self):
        rng = np.random.default_rng(2)
        for d in (4, 25):
            y = np.array([2, 5, 9, 5, 7, 2, 5, 3])
            x = rng.normal(size=(len(y), d))
            q = rng.normal(size=(91, d))
            center = rng.normal(size=d)
            task = Task(x, q)
            labels, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
            sx, sq = unit(x-center), unit(q-center)
            actual = classify(task, y, q, sx, sq)
            direct = []
            for c in labels:
                a = x[y == c]
                w = len(a)/(len(a)+1)
                cov = np.cov(a) if len(a)==1 else np.cov(a.T)
                mat = np.eye(d) + w*cov + (1-w)*np.cov(x.T)
                diff = q - a.mean(0)
                direct.append(((diff @ np.linalg.inv(mat))*diff).sum(1))
            np.testing.assert_allclose(task.distances(inv, counts), np.array(direct).T, atol=1e-10)
            np.testing.assert_array_equal(actual['cnaps'], labels[np.argmin(direct, axis=0)])
            for name, a, b in [('simpleshot', sx, sq), ('protonet', x, q)]:
                scores = [np.linalg.norm(b-a[y==c].mean(0), axis=1) for c in labels]
                np.testing.assert_array_equal(actual[name], labels[np.argmin(scores, axis=0)])


if __name__ == '__main__':
    unittest.main()
