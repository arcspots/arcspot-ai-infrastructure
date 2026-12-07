class TokenBudget:
    """Track token capacity reserved by active inference requests.

    Mutations must be serialized by the owning orchestrator.
    """

    __slots__ = ("_capacity", "_reserved")

    def __init__(self, capacity: int) -> None:
        self._validate_positive_integer(capacity, "capacity")
        self._capacity = capacity
        self._reserved = 0

    @staticmethod
    def _validate_positive_integer(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def reserved(self) -> int:
        return self._reserved

    @property
    def available(self) -> int:
        return self._capacity - self._reserved

    @property
    def utilization(self) -> float:
        return self._reserved / self._capacity

    def can_reserve(self, tokens: int) -> bool:
        self._validate_positive_integer(tokens, "tokens")
        return tokens <= self.available

    def try_reserve(self, tokens: int) -> bool:
        if not self.can_reserve(tokens):
            return False

        self._reserved += tokens
        return True

    def release(self, tokens: int) -> None:
        self._validate_positive_integer(tokens, "tokens")

        if tokens > self._reserved:
            raise RuntimeError("Token budget release exceeds reserved capacity")

        self._reserved -= tokens
