"""Numerical checks independent of Phoenix and the tied-vote convention."""
import unittest

import numpy as np

from readouts import prefixes, vote


class Readouts(unittest.TestCase):
    def test_plurality_and_ties(self):
        votes=np.array([[7,4,1,4,7],[5,9,7,9,7],[4,8,1,5,2],[1,3,8,8,8]])
        np.testing.assert_array_equal(vote(votes),[7,9,4,8])

    def test_prefixes_match_stable_full_search(self):
        rng=np.random.default_rng(1)
        x=rng.integers(0,3,(2000,8))
        y=rng.integers(0,3,(24,8))
        order=rng.permutation(len(x))
        for budget,k in prefixes(x,y,order).items():
            full=np.argsort(-(y @ x[order[:budget]].T),axis=1,kind="stable")
            np.testing.assert_array_equal(k,full[:,:5])


if __name__=="__main__":
    unittest.main()
