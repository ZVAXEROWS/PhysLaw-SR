import numpy as np

from physlaw.expr import evaluate
from physlaw.tasks import DEV_LAWS, make_data


def test_split_sizes_and_ranges():
    d = make_data(DEV_LAWS["power"], np.random.default_rng(0))
    assert [len(s.x) for s in (d.train, d.holdout, d.validation, d.test)] == [60, 20, 20, 80]
    assert d.holdout.x.min() > max(d.train.x.max(), d.validation.x.max())
    assert (d.test.x > 5).sum() == 40


def test_same_seed_same_data():
    a, b = (make_data(DEV_LAWS["power"], np.random.default_rng(1), 0.1) for _ in range(2))
    np.testing.assert_array_equal(a.train.y, b.train.y)


def test_test_split_is_clean():
    law = DEV_LAWS["power"]
    d = make_data(law, np.random.default_rng(2), noise=0.1)
    np.testing.assert_allclose(d.test.y, evaluate(law.expr, d.test.x))
    assert not np.allclose(d.train.y, evaluate(law.expr, d.train.x))


def test_all_five_laws():
    assert set(DEV_LAWS) == {"exponential", "power", "logarithmic", "polynomial", "logistic"}
