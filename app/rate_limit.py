import asyncio
import math
import time
from collections import OrderedDict
from dataclasses import dataclass

from prometheus_client import Counter


# ============================================================
# MÉTRICAS PROMETHEUS — RATE LIMITING
# ============================================================

RATE_LIMIT_REJECTIONS = Counter(
    "arcspot_rate_limit_rejected_total",
    "Total requests rejected by the rate limiter",
)


# ============================================================
# ESTADO DE CADA CLIENTE
# ============================================================

@dataclass
class ClientBucket:
    """Armazena os tokens disponíveis e o instante da última atualização."""

    tokens: float
    updated_at: float


# ============================================================
# TOKEN BUCKET RATE LIMITER
# ============================================================

class TokenBucketRateLimiter:
    """
    Limita a frequência de requisições por cliente.

    Cada cliente possui um balde com capacidade máxima de tokens.
    Uma requisição consome um token; os tokens são recuperados
    gradualmente conforme a taxa de reposição configurada.

    O armazenamento de clientes é limitado para evitar crescimento
    ilimitado de memória.
    """

    def __init__(
        self,
        capacity: int = 60,
        refill_rate: float = 1.0,
        max_clients: int = 10_000,
    ):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")

        if refill_rate <= 0:
            raise ValueError("refill_rate must be positive")

        if max_clients < 1:
            raise ValueError("max_clients must be at least 1")

        self.capacity = capacity
        self.refill_rate = refill_rate
        self.max_clients = max_clients

        # OrderedDict permite remover o cliente menos recentemente usado.
        self._clients: OrderedDict[str, ClientBucket] = OrderedDict()

        # Protege atualizações concorrentes dos baldes.
        self._lock = asyncio.Lock()

    @property
    def tracked_clients(self) -> int:
        """Quantidade de clientes atualmente armazenados."""
        return len(self._clients)

    async def allow(self, client_id: str) -> tuple[bool, float]:
        """
        Verifica se o cliente pode realizar uma requisição.

        Retorna:
            (True, 0): requisição permitida.
            (False, segundos): requisição rejeitada e tempo estimado
                               até a disponibilidade de um token.
        """

        if not client_id:
            client_id = "unknown"

        now = time.monotonic()

        async with self._lock:

            bucket = self._clients.get(client_id)

            # Primeiro acesso: cria um balde cheio.
            if bucket is None:

                # Remove o cliente menos recentemente utilizado
                # quando o armazenamento atinge sua capacidade.
                if len(self._clients) >= self.max_clients:
                    self._clients.popitem(last=False)

                bucket = ClientBucket(
                    tokens=float(self.capacity),
                    updated_at=now,
                )

                self._clients[client_id] = bucket

            else:

                # Recupera tokens de acordo com o tempo decorrido.
                elapsed = max(0.0, now - bucket.updated_at)

                bucket.tokens = min(
                    float(self.capacity),
                    bucket.tokens + elapsed * self.refill_rate,
                )

                bucket.updated_at = now

                # Atualiza a posição do cliente no LRU.
                self._clients.move_to_end(client_id)

            # Consome um token quando existe capacidade.
            if bucket.tokens >= 1.0:

                bucket.tokens -= 1.0

                return True, 0.0

            # Calcula quanto tempo falta para recuperar um token.
            missing_tokens = 1.0 - bucket.tokens

            retry_after = missing_tokens / self.refill_rate

            RATE_LIMIT_REJECTIONS.inc()

            return False, max(retry_after, 0.001)