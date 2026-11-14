import asyncio
import time

from prometheus_client import Counter, Gauge, Histogram


# ============================================================
# MÉTRICAS PROMETHEUS — CONTROLE DE CAPACIDADE
# ============================================================

ACTIVE_REQUESTS = Gauge(
    "arcspot_inference_active_requests",
    "Number of inference requests currently executing",
)

WAITING_REQUESTS = Gauge(
    "arcspot_inference_waiting_requests",
    "Number of inference requests waiting for an available slot",
)

QUEUE_REJECTED = Counter(
    "arcspot_inference_queue_rejected_total",
    "Total requests rejected because the inference queue is full",
)

QUEUE_TIMEOUTS = Counter(
    "arcspot_inference_queue_timeouts_total",
    "Total requests that exceeded the inference queue wait timeout",
)

QUEUE_WAIT_DURATION = Histogram(
    "arcspot_inference_queue_wait_seconds",
    "Time requests spend waiting for an inference slot",
)


# ============================================================
# EXCEÇÕES DE ADMISSÃO
# ============================================================

class AdmissionRejected(Exception):
    """A fila atingiu sua capacidade máxima."""


class AdmissionTimeout(Exception):
    """A requisição excedeu o tempo máximo de espera."""


# ============================================================
# CONTROLADOR DE ADMISSÃO
# ============================================================

class AdmissionController:
    """
    Controla a quantidade de inferências simultâneas e a fila.

    A fila é limitada e protegida por asyncio.Condition.
    O contador de requisições ativas é atualizado de maneira
    atômica dentro do lock.
    """

    def __init__(
        self,
        max_concurrency: int = 2,
        max_queue_size: int = 10,
        queue_timeout_seconds: float = 30.0,
    ):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")

        if max_queue_size < 0:
            raise ValueError("max_queue_size cannot be negative")

        if queue_timeout_seconds <= 0:
            raise ValueError("queue_timeout_seconds must be positive")

        self.max_concurrency = max_concurrency
        self.max_queue_size = max_queue_size
        self.queue_timeout_seconds = queue_timeout_seconds

        self._active = 0
        self._waiting = 0

        self._condition = asyncio.Condition()

    @property
    def active(self) -> int:
        return self._active

    @property
    def waiting(self) -> int:
        return self._waiting

    async def acquire(self):
        """
        Reserva uma vaga imediatamente ou aguarda na fila.

        A verificação da capacidade e a atualização dos
        contadores acontecem dentro da mesma seção crítica.
        """

        started_at = time.perf_counter()

        async with self._condition:

            # Não permite que novas requisições ultrapassem
            # requisições que já estão aguardando.
            if (
                self._active < self.max_concurrency
                and self._waiting == 0
            ):
                self._active += 1
                ACTIVE_REQUESTS.set(self._active)

                QUEUE_WAIT_DURATION.observe(0)

                return AdmissionLease(self)

            # A fila já atingiu seu limite.
            if self._waiting >= self.max_queue_size:
                QUEUE_REJECTED.inc()

                raise AdmissionRejected(
                    "Inference capacity exhausted. Queue is full."
                )

            # Registra a entrada na fila.
            self._waiting += 1
            WAITING_REQUESTS.set(self._waiting)

            try:

                # Aguarda uma vaga respeitando o timeout.
                await asyncio.wait_for(
                    self._condition.wait_for(
                        lambda: self._active < self.max_concurrency
                    ),
                    timeout=self.queue_timeout_seconds,
                )

                # Reserva a vaga enquanto ainda possui o lock.
                self._active += 1
                ACTIVE_REQUESTS.set(self._active)

            except asyncio.TimeoutError as exc:

                QUEUE_TIMEOUTS.inc()

                raise AdmissionTimeout(
                    "Inference queue wait timeout exceeded."
                ) from exc

            finally:

                # Executado em sucesso, timeout ou cancelamento.
                self._waiting -= 1
                WAITING_REQUESTS.set(self._waiting)

            QUEUE_WAIT_DURATION.observe(
                time.perf_counter() - started_at
            )

            return AdmissionLease(self)

    async def release(self):
        """Libera uma vaga e acorda as requisições aguardando."""

        async with self._condition:

            if self._active <= 0:
                raise RuntimeError(
                    "Admission controller released without an active slot."
                )

            self._active -= 1
            ACTIVE_REQUESTS.set(self._active)

            self._condition.notify_all()


# ============================================================
# LEASE — CONTROLE SEGURO DA LIBERAÇÃO
# ============================================================

class AdmissionLease:
    """
    Representa uma vaga reservada no controlador.

    A liberação é idempotente: chamar release mais de uma vez
    não libera a mesma vaga novamente.
    """

    def __init__(self, controller: AdmissionController):
        self._controller = controller
        self._released = False
        self._release_task: asyncio.Task | None = None

    async def release(self):
        if self._release_task is None:
            self._released = True
            self._release_task = asyncio.create_task(
                self._controller.release()
            )

        await asyncio.shield(self._release_task)
