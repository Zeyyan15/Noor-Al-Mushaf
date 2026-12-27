import random

from ml.seed import set_global_seed


def test_python_random_seed_is_repeatable() -> None:
    set_global_seed(123)
    first = random.random()
    set_global_seed(123)
    second = random.random()
    assert first == second
