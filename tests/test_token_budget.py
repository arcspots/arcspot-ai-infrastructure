import pytest

from app.token_budget import TokenBudget


def test_initial_budget():
    budget = TokenBudget(2048)

    assert budget.capacity == 2048
    assert budget.reserved == 0
    assert budget.available == 2048
    assert budget.utilization == 0.0


def test_reserve_tokens():
    budget = TokenBudget(2048)

    assert budget.try_reserve(700) is True
    assert budget.reserved == 700
    assert budget.available == 1348


def test_multiple_reservations():
    budget = TokenBudget(2048)

    assert budget.try_reserve(700) is True
    assert budget.try_reserve(700) is True
    assert budget.reserved == 1400
    assert budget.available == 648


def test_exact_capacity():
    budget = TokenBudget(2048)

    assert budget.try_reserve(2048) is True
    assert budget.available == 0
    assert budget.utilization == 1.0


def test_rejects_request_larger_than_capacity():
    budget = TokenBudget(2048)

    assert budget.try_reserve(2049) is False
    assert budget.reserved == 0


def test_rejects_aggregate_capacity_exhaustion():
    budget = TokenBudget(2048)

    assert budget.try_reserve(700) is True
    assert budget.try_reserve(700) is True
    assert budget.try_reserve(700) is False

    assert budget.reserved == 1400
    assert budget.available == 648


def test_release_restores_capacity():
    budget = TokenBudget(2048)

    assert budget.try_reserve(700) is True
    budget.release(700)

    assert budget.reserved == 0
    assert budget.available == 2048


def test_partial_release():
    budget = TokenBudget(2048)

    assert budget.try_reserve(1000) is True
    budget.release(400)

    assert budget.reserved == 600
    assert budget.available == 1448


def test_can_reserve_does_not_mutate_state():
    budget = TokenBudget(100)

    assert budget.can_reserve(100) is True
    assert budget.reserved == 0


def test_capacity_reusable_after_release():
    budget = TokenBudget(100)

    assert budget.try_reserve(100) is True
    assert budget.try_reserve(1) is False

    budget.release(100)

    assert budget.try_reserve(100) is True


def test_release_exceeding_reservation():
    budget = TokenBudget(2048)
    budget.try_reserve(100)

    with pytest.raises(RuntimeError):
        budget.release(101)

    assert budget.reserved == 100


def test_release_without_reservation():
    budget = TokenBudget(2048)

    with pytest.raises(RuntimeError):
        budget.release(1)

    assert budget.reserved == 0


@pytest.mark.parametrize("capacity", [0, -1, True, False, 1.5, "2048", None])
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        TokenBudget(capacity)


@pytest.mark.parametrize("tokens", [0, -1, True, False, 1.5, "100", None])
@pytest.mark.parametrize("operation", ["can_reserve", "try_reserve", "release"])
def test_invalid_token_amount(tokens, operation):
    budget = TokenBudget(2048)

    with pytest.raises(ValueError):
        getattr(budget, operation)(tokens)

    assert budget.reserved == 0
    assert budget.available == 2048
