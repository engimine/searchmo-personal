import math

from searchmo_personal.metrics import mrr, ndcg_at_k


def test_mrr_top1():
    assert mrr([5, 1, 2, 3], ideal=5) == 1.0


def test_mrr_position_3():
    assert math.isclose(mrr([1, 2, 5, 3], ideal=5), 1 / 3)


def test_mrr_not_present():
    assert mrr([1, 2, 3], ideal=99) == 0.0


def test_ndcg_top1_perfect():
    assert math.isclose(ndcg_at_k([5, 1, 2, 3], ideal=5, k=10), 1.0)


def test_ndcg_lower_position():
    val = ndcg_at_k([1, 2, 5, 3], ideal=5, k=10)
    assert 0.0 < val < 1.0


def test_ndcg_not_present():
    assert ndcg_at_k([1, 2, 3], ideal=99, k=10) == 0.0
