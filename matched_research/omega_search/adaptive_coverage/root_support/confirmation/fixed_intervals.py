"""Paired clean and fixed-human test-image intervals for the vote transform."""
from pathlib import Path

from fixed_label_intervals import FRESH, HARD, ORIGINAL, PC, compare


SQRT = "sqrt_vote_discount_support"
RAW = "vote_discount_support"
ORIGINAL_VOTE = {SQRT: ("cifar100_root_support_20261203", "accuracy.csv"),
                 RAW: ("cifar100_residual_support_20261203", "accuracy.csv"),
                 HARD: ORIGINAL[HARD], PC: ORIGINAL[PC]}
FRESH_VOTE = {SQRT: f"cifar100_sqrt_vote_fresh_20261203/{SQRT}",
              RAW: f"cifar100_sqrt_vote_fresh_20261203/{RAW}", HARD: FRESH[HARD], PC: FRESH[PC]}


if __name__ == "__main__":
    destination = Path(__file__).with_name("fixed_label_intervals.csv")
    compare(ORIGINAL_VOTE, FRESH_VOTE, ((SQRT, PC), (SQRT, HARD), (SQRT, RAW)), destination)
