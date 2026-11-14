import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_json(path: Path) -> dict[str, Any]:
    """Carrega e valida um relatório JSON."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Não foi possível ler {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Formato inválido em {path}: esperado objeto JSON.")

    return data


def find_latest_comparison() -> Path:
    """Localiza o relatório consolidado mais recente."""
    files = list(REPORTS_DIR.glob("benchmark_comparison_*.json"))

    if not files:
        raise FileNotFoundError(
            f"Nenhum relatório encontrado em {REPORTS_DIR}"
        )

    def report_timestamp(path: Path) -> datetime:
        data = load_json(path)
        timestamp = data.get("generated_at_utc")

        if not timestamp:
            return datetime.fromtimestamp(
                path.stat().st_mtime,
                tz=timezone.utc,
            )

        return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

    return max(files, key=report_timestamp)


def _is_finite_number(value: Any) -> bool:
    """Aceita apenas numeros reais finitos, excluindo booleanos."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_number(
    experiment: dict[str, Any],
    field: str,
    index: int,
    minimum: float | None = None,
    maximum: float | None = None,
    allow_none: bool = False,
) -> None:
    value = experiment[field]

    if value is None and allow_none:
        return

    if not _is_finite_number(value):
        raise ValueError(
            f"Valor numerico invalido em {field}, experimento {index}."
        )

    if minimum is not None and value < minimum:
        raise ValueError(
            f"Valor abaixo do minimo em {field}, experimento {index}."
        )

    if maximum is not None and value > maximum:
        raise ValueError(
            f"Valor acima do maximo em {field}, experimento {index}."
        )


def _validate_integer(
    value: Any,
    field: str,
    index: int,
    minimum: int,
) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"Valor inteiro invalido em {field}, experimento {index}."
        )

    if value < minimum:
        raise ValueError(
            f"Valor abaixo do minimo em {field}, experimento {index}."
        )


def validate_report(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Valida estrutura, tipos e consistencia das metricas."""
    if not isinstance(data, dict):
        raise ValueError("O relatorio precisa ser um objeto JSON.")

    experiments = data.get("experiments")

    if not isinstance(experiments, list) or not experiments:
        raise ValueError("O relatorio nao contem experimentos validos.")

    required_fields = [
        "concurrency",
        "requests",
        "successful",
        "failed",
        "success_rate",
        "error_rate",
        "requests_per_second",
        "completion_tokens_per_second",
        "latency_p50",
        "latency_p95",
        "ttft_p50",
        "ttft_p95",
        "token_usage_coverage",
        "batch_duration_seconds",
    ]

    validated = []
    seen_concurrency = set()

    for index, experiment in enumerate(experiments):
        if not isinstance(experiment, dict):
            raise ValueError(
                f"Experimento {index} nao e um objeto JSON."
            )

        missing = [
            field
            for field in required_fields
            if field not in experiment
        ]

        if missing:
            raise ValueError(
                f"Experimento {index} sem campos obrigatorios: {missing}"
            )

        _validate_integer(
            experiment["concurrency"], "concurrency", index, 1
        )
        _validate_integer(
            experiment["requests"], "requests", index, 1
        )
        _validate_integer(
            experiment["successful"], "successful", index, 0
        )
        _validate_integer(
            experiment["failed"], "failed", index, 0
        )

        concurrency = experiment["concurrency"]

        if concurrency in seen_concurrency:
            raise ValueError(
                f"Concorrencia duplicada: C{concurrency}."
            )

        seen_concurrency.add(concurrency)

        requests = experiment["requests"]
        successful = experiment["successful"]
        failed = experiment["failed"]

        if successful + failed != requests:
            raise ValueError(
                f"Contagem inconsistente de requisicoes no experimento {index}."
            )

        numeric_fields = [
            ("success_rate", 0, 1, False),
            ("error_rate", 0, 1, False),
            ("requests_per_second", 0, None, False),
            ("completion_tokens_per_second", 0, None, True),
            ("latency_p50", 0, None, True),
            ("latency_p95", 0, None, False),
            ("ttft_p50", 0, None, True),
            ("ttft_p95", 0, None, True),
            ("token_usage_coverage", 0, 1, False),
            ("batch_duration_seconds", 0, None, False),
        ]

        for field, minimum, maximum, allow_none in numeric_fields:
            _validate_number(
                experiment,
                field,
                index,
                minimum=minimum,
                maximum=maximum,
                allow_none=allow_none,
            )

        if experiment["batch_duration_seconds"] <= 0:
            raise ValueError(
                f"Duracao do benchmark invalida no experimento {index}."
            )

        if experiment["latency_p95"] <= 0:
            raise ValueError(
                f"Latencia P95 invalida no experimento {index}."
            )

        expected_success_rate = successful / requests
        expected_error_rate = failed / requests

        if not math.isclose(
            experiment["success_rate"],
            expected_success_rate,
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Success rate inconsistente no experimento {index}."
            )

        if not math.isclose(
            experiment["error_rate"],
            expected_error_rate,
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Error rate inconsistente no experimento {index}."
            )

        coverage = experiment["token_usage_coverage"]
        token_rate = experiment["completion_tokens_per_second"]

        if coverage == 0 and token_rate is not None:
            raise ValueError(
                f"Throughput de tokens sem cobertura no experimento {index}."
            )

        if coverage > 0 and token_rate is None:
            raise ValueError(
                f"Throughput de tokens ausente com cobertura positiva no experimento {index}."
            )

        p50 = experiment["latency_p50"]
        p95 = experiment["latency_p95"]

        if p50 is not None and p50 > p95:
            raise ValueError(
                f"Latencia P50 maior que P95 no experimento {index}."
            )

        ttft_p50 = experiment["ttft_p50"]
        ttft_p95 = experiment["ttft_p95"]

        if (
            ttft_p50 is not None
            and ttft_p95 is not None
            and ttft_p50 > ttft_p95
        ):
            raise ValueError(
                f"TTFT P50 maior que P95 no experimento {index}."
            )

        validated.append(experiment)

    return sorted(
        validated,
        key=lambda item: item["concurrency"],
    )


def percentage_change(current: float, baseline: float) -> float | None:
    """Calcula variação percentual em relação à referência."""
    if baseline == 0:
        return None

    return ((current - baseline) / baseline) * 100


def rounded(value: float | None, digits: int = 3) -> float | None:
    if value is None:
        return None

    return round(value, digits)


def _validate_resource_stat(
    value: Any,
    field: str,
) -> dict[str, Any]:
    """Valida estatisticas agregadas de uma metrica de recursos."""
    if not isinstance(value, dict):
        raise ValueError(f"Estatistica de recurso invalida: {field}.")

    count = value.get("count")

    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError(f"Contagem invalida em {field}.")

    result = {"count": count}

    for key in ("min", "mean", "max"):
        number = value.get(key)

        if count == 0 and number is None:
            result[key] = None
            continue

        if (
            not isinstance(number, (int, float))
            or isinstance(number, bool)
            or not math.isfinite(number)
            or number < 0
        ):
            raise ValueError(f"Valor invalido em {field}.{key}.")

        result[key] = number

    if count > 0 and not (
        result["min"] <= result["mean"] <= result["max"]
    ):
        raise ValueError(f"Ordem estatistica inconsistente em {field}.")

    return result


def analyze_resource_metrics(
    experiments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Consolida recursos do sistema e processos sem inferir gargalos."""
    available = [
        item for item in experiments
        if item.get("resource_metrics") is not None
    ]

    if not available:
        return {
            "available": False,
            "reason": "Relatorios sem metricas de recursos.",
            "experiments": [],
            "missing_concurrencies": [],
            "warnings": [],
        }

    results = []
    warnings = []
    missing = [
        item["concurrency"]
        for item in experiments
        if item.get("resource_metrics") is None
    ]

    for experiment in available:
        concurrency = experiment["concurrency"]
        resource = experiment["resource_metrics"]

        if not isinstance(resource, dict):
            raise ValueError(
                f"resource_metrics invalido no cenario C{concurrency}."
            )

        sample_count = resource.get("sample_count")
        sampling_errors = resource.get("sampling_errors")

        for field, value in (
            ("sample_count", sample_count),
            ("sampling_errors", sampling_errors),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"{field} invalido em resource_metrics C{concurrency}."
                )

        interval = resource.get("sampling_interval_seconds")
        duration = resource.get("duration_seconds")

        for field, value in (
            ("sampling_interval_seconds", interval),
            ("duration_seconds", duration),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"{field} invalido em resource_metrics C{concurrency}."
                )

        raw_system = resource.get("system")
        raw_processes = resource.get("processes")

        if not isinstance(raw_system, dict):
            raise ValueError(f"system ausente ou invalido em C{concurrency}.")

        if not isinstance(raw_processes, dict):
            raise ValueError(f"processes ausente ou invalido em C{concurrency}.")

        system = {
            key: _validate_resource_stat(
                raw_system.get(key),
                f"C{concurrency}.system.{key}",
            )
            for key in (
                "cpu_percent",
                "memory_percent",
                "memory_available_bytes",
                "memory_used_bytes",
            )
        }

        processes = {}

        for label, process in raw_processes.items():
            if not isinstance(label, str) or not isinstance(process, dict):
                raise ValueError(
                    f"Processo invalido em resource_metrics C{concurrency}."
                )

            identity = {
                "pid": process.get("pid"),
                "name": process.get("name"),
            }

            pid = identity["pid"]
            if pid is not None and (
                not isinstance(pid, int)
                or isinstance(pid, bool)
                or pid <= 0
            ):
                raise ValueError(
                    f"PID invalido para {label} em C{concurrency}."
                )

            process_errors = process.get("sampling_errors", 0)
            if (
                not isinstance(process_errors, int)
                or isinstance(process_errors, bool)
                or process_errors < 0
            ):
                raise ValueError(
                    f"sampling_errors invalido para {label} em C{concurrency}."
                )

            status_counts = process.get("sample_status_counts", {})
            if not isinstance(status_counts, dict):
                raise ValueError(
                    f"sample_status_counts invalido para {label} em C{concurrency}."
                )

            for status, count in status_counts.items():
                if (
                    not isinstance(status, str)
                    or not isinstance(count, int)
                    or isinstance(count, bool)
                    or count < 0
                ):
                    raise ValueError(
                        f"Status de coleta invalido para {label} em C{concurrency}."
                    )

            raw_metrics = process.get("metrics")
            if not isinstance(raw_metrics, dict):
                raise ValueError(
                    f"Metricas ausentes para {label} em C{concurrency}."
                )

            metrics = {
                metric: _validate_resource_stat(
                    stats,
                    f"C{concurrency}.processes.{label}.{metric}",
                )
                for metric, stats in raw_metrics.items()
            }

            processes[label] = {
                "identity": identity,
                "sample_status_counts": status_counts,
                "sampling_errors": process_errors,
                "metrics": metrics,
            }

            if process_errors:
                warnings.append(
                    f"C{concurrency}: {label} teve "
                    f"{process_errors} erro(s) de coleta."
                )

        if sampling_errors:
            warnings.append(
                f"C{concurrency}: monitor registrou "
                f"{sampling_errors} erro(s) de coleta."
            )

        if sample_count == 0:
            warnings.append(
                f"C{concurrency}: nenhuma amostra de recursos foi coletada."
            )

        results.append({
            "concurrency": concurrency,
            "sample_count": sample_count,
            "sampling_errors": sampling_errors,
            "sampling_interval_seconds": interval,
            "duration_seconds": duration,
            "scope": resource.get("scope"),
            "system": system,
            "processes": processes,
        })

    if missing:
        warnings.append(
            "Metricas de recursos ausentes nos cenarios: "
            + ", ".join(f"C{value}" for value in missing)
            + "."
        )

    return {
        "available": True,
        "experiments": results,
        "missing_concurrencies": missing,
        "warnings": warnings,
    }


def analyze_experiments(
    experiments: list[dict[str, Any]],
    baseline_concurrency: int,
) -> dict[str, Any]:
    """Calcula escalabilidade, latencia e throughput sem inventar dados."""
    if (
        not isinstance(baseline_concurrency, int)
        or isinstance(baseline_concurrency, bool)
        or baseline_concurrency <= 0
    ):
        raise ValueError("Baseline de concorrencia invalido.")

    baseline = next(
        (
            item
            for item in experiments
            if item["concurrency"] == baseline_concurrency
        ),
        None,
    )

    if baseline is None:
        raise ValueError(
            f"Concorrencia de referencia C{baseline_concurrency} nao encontrada."
        )

    best_throughput = max(
        experiments,
        key=lambda item: (
            item["requests_per_second"],
            item["success_rate"],
            -item["latency_p95"],
        ),
    )

    best_latency = min(
        experiments,
        key=lambda item: (
            -item["success_rate"],
            item["latency_p95"],
            item["concurrency"],
        ),
    )

    token_candidates = [
        item
        for item in experiments
        if item["completion_tokens_per_second"] is not None
    ]

    best_token_throughput = (
        max(
            token_candidates,
            key=lambda item: (
                item["completion_tokens_per_second"],
                item["success_rate"],
                -item["latency_p95"],
            ),
        )
        if token_candidates
        else None
    )

    scaling_results = []

    for experiment in experiments:
        concurrency = experiment["concurrency"]

        throughput_gain = percentage_change(
            experiment["requests_per_second"],
            baseline["requests_per_second"],
        )

        latency_penalty = percentage_change(
            experiment["latency_p95"],
            baseline["latency_p95"],
        )

        concurrency_multiplier = concurrency / baseline_concurrency

        throughput_multiplier = (
            experiment["requests_per_second"]
            / baseline["requests_per_second"]
            if baseline["requests_per_second"] > 0
            else None
        )

        scaling_efficiency = None

        if throughput_multiplier is not None:
            scaling_efficiency = (
                throughput_multiplier / concurrency_multiplier
            ) * 100

        scaling_results.append(
            {
                "concurrency": concurrency,
                "requests_per_second": rounded(
                    experiment["requests_per_second"]
                ),
                "completion_tokens_per_second": rounded(
                    experiment["completion_tokens_per_second"]
                ),
                "throughput_gain_vs_baseline_percent": rounded(
                    throughput_gain
                ),
                "latency_p95_penalty_vs_baseline_percent": rounded(
                    latency_penalty
                ),
                "concurrency_multiplier": rounded(
                    concurrency_multiplier
                ),
                "throughput_multiplier": rounded(
                    throughput_multiplier
                ),
                "scaling_efficiency_percent": rounded(
                    scaling_efficiency
                ),
                "success_rate": rounded(
                    experiment["success_rate"] * 100,
                    2,
                ),
                "error_rate": rounded(
                    experiment["error_rate"] * 100,
                    2,
                ),
                "token_usage_coverage": rounded(
                    experiment["token_usage_coverage"] * 100,
                    2,
                ),
            }
        )

    incremental_scaling = []

    for previous, current in zip(experiments, experiments[1:]):
        concurrency_growth = (
            current["concurrency"] / previous["concurrency"]
        )

        throughput_growth = (
            current["requests_per_second"]
            / previous["requests_per_second"]
            if previous["requests_per_second"] > 0
            else None
        )

        efficiency = None

        if throughput_growth is not None:
            efficiency = (
                throughput_growth / concurrency_growth
            ) * 100

        incremental_scaling.append(
            {
                "from_concurrency": previous["concurrency"],
                "to_concurrency": current["concurrency"],
                "throughput_gain_percent": rounded(
                    percentage_change(
                        current["requests_per_second"],
                        previous["requests_per_second"],
                    )
                ),
                "latency_p95_change_percent": rounded(
                    percentage_change(
                        current["latency_p95"],
                        previous["latency_p95"],
                    )
                ),
                "incremental_scaling_efficiency_percent": rounded(
                    efficiency
                ),
            }
        )

    recommendations = {
        "lowest_latency": {
            "concurrency": best_latency["concurrency"],
            "reason": (
                "Apresentou a menor latencia P95 considerando primeiro a taxa de sucesso."
            ),
        },
        "highest_request_throughput": {
            "concurrency": best_throughput["concurrency"],
            "reason": (
                "Apresentou o maior throughput de requisicoes por segundo."
            ),
        },
        "highest_token_throughput": (
            {
                "concurrency": best_token_throughput["concurrency"],
                "reason": (
                    "Apresentou a maior geracao agregada de tokens por segundo."
                ),
            }
            if best_token_throughput is not None
            else None
        ),
        "general_assessment": (
            "Nao existe um vencedor universal. A configuracao deve ser "
            "selecionada conforme latencia, capacidade de processamento, "
            "taxa de sucesso e limites da infraestrutura."
        ),
    }

    warnings = []

    for experiment in experiments:
        concurrency = experiment["concurrency"]

        if experiment["failed"] > 0:
            warnings.append(
                f"C{concurrency}: {experiment['failed']} requisicoes falharam."
            )

        if experiment["token_usage_coverage"] < 1:
            warnings.append(
                f"C{concurrency}: cobertura de uso de tokens abaixo de 100%."
            )

    for previous, current in zip(
        incremental_scaling,
        incremental_scaling[1:],
    ):
        previous_efficiency = previous[
            "incremental_scaling_efficiency_percent"
        ]
        current_efficiency = current[
            "incremental_scaling_efficiency_percent"
        ]

        if (
            previous_efficiency is not None
            and current_efficiency is not None
            and current_efficiency < previous_efficiency
        ):
            warnings.append(
                "Reducao da eficiencia de escala observada entre "
                f"C{current['from_concurrency']} e "
                f"C{current['to_concurrency']}."
            )

    resource_analysis = analyze_resource_metrics(experiments)
    warnings.extend(resource_analysis["warnings"])

    return {
        "baseline_concurrency": baseline_concurrency,
        "resource_analysis": {
            key: value
            for key, value in resource_analysis.items()
            if key != "warnings"
        },
        "baseline_requests_per_second": rounded(
            baseline["requests_per_second"]
        ),
        "baseline_latency_p95_seconds": rounded(
            baseline["latency_p95"]
        ),
        "scaling_analysis": scaling_results,
        "incremental_scaling": incremental_scaling,
        "recommendations": recommendations,
        "warnings": warnings,
    }


def print_analysis(report: dict[str, Any]) -> None:
    """Apresenta os resultados no terminal."""
    analysis = report["analysis"]

    def fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return "N/A"
        return f"{value:.{digits}f}"

    print("\nARCSPOT AI INFRASTRUCTURE")
    print("AUTOMATED PERFORMANCE ANALYSIS")
    print("=" * 100)
    print(f"\nEngine: {report.get('engine', 'N/A')}")
    print(f"Modelo: {report.get('model', 'N/A')}")
    print(f"Referencia: C{analysis['baseline_concurrency']}")

    print("\nANALISE DE ESCALABILIDADE")
    print("-" * 100)
    print(
        f"{'Cenario':<12}"
        f"{'Req/s':>12}"
        f"{'Tokens/s':>14}"
        f"{'Ganho (%)':>13}"
        f"{'P95 penal. (%)':>17}"
        f"{'Eficiencia (%)':>18}"
    )

    for item in analysis["scaling_analysis"]:
        print(
            f"C{item['concurrency']:<11}"
            f"{fmt(item['requests_per_second']):>12}"
            f"{fmt(item['completion_tokens_per_second']):>14}"
            f"{fmt(item['throughput_gain_vs_baseline_percent'], 2):>13}"
            f"{fmt(item['latency_p95_penalty_vs_baseline_percent'], 2):>17}"
            f"{fmt(item['scaling_efficiency_percent'], 2):>18}"
        )

    print("\nRECOMENDACOES")
    print("-" * 100)

    recommendations = analysis["recommendations"]

    for key, label in [
        ("lowest_latency", "Menor latencia"),
        ("highest_request_throughput", "Maior throughput de requisicoes"),
        ("highest_token_throughput", "Maior throughput de tokens"),
    ]:
        item = recommendations[key]

        if item is None:
            print(f"{label}: N/A (dados insuficientes)")
        else:
            print(
                f"{label}: C{item['concurrency']} - {item['reason']}"
            )

    print(f"\n{recommendations['general_assessment']}")
    resource_analysis = analysis.get("resource_analysis", {})

    print("\nANALISE DE RECURSOS")
    print("-" * 100)

    if not resource_analysis.get("available"):
        print(resource_analysis.get(
            "reason",
            "Metricas de recursos indisponiveis.",
        ))
    else:
        for item in resource_analysis.get("experiments", []):
            concurrency = item["concurrency"]
            system = item["system"]

            cpu = system["cpu_percent"]["mean"]
            memory = system["memory_percent"]["mean"]
            available_mib = (
                system["memory_available_bytes"]["mean"] / (1024 ** 2)
            )

            print(
                f"\nC{concurrency} | "
                f"CPU sistema: {cpu:.2f}% | "
                f"RAM sistema: {memory:.2f}% | "
                f"RAM disponivel: {available_mib:.1f} MiB"
            )
            print(
                f"Amostras: {item['sample_count']} | "
                f"Erros de coleta: {item['sampling_errors']}"
            )

            for label, process in item["processes"].items():
                metrics = process["metrics"]
                cpu_stats = metrics.get("cpu_percent")
                rss_stats = metrics.get("rss_bytes")

                process_cpu = (
                    f"{cpu_stats['mean']:.2f}%"
                    if cpu_stats and cpu_stats["mean"] is not None
                    else "N/A"
                )
                process_rss = (
                    f"{rss_stats['mean'] / (1024 ** 2):.1f} MiB"
                    if rss_stats and rss_stats["mean"] is not None
                    else "N/A"
                )

                print(
                    f"  {label:<20} "
                    f"CPU: {process_cpu:>10} | "
                    f"RSS: {process_rss:>12} | "
                    f"Erros: {process['sampling_errors']}"
                )

        print(
            "\nNota: CPU de processo pode exceder 100% quando utiliza "
            "multiplos nucleos. RSS e memoria residente do processo; "
            "nao representa VRAM."
        )

    print("\nALERTAS")
    print("-" * 100)

    if analysis["warnings"]:
        for warning in analysis["warnings"]:
            print(f"- {warning}")
    else:
        print("Nenhum alerta identificado.")

    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analisa relatórios de benchmark do ARCSPOT."
    )

    parser.add_argument(
        "--input",
        type=Path,
        help="Caminho do relatório consolidado.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Caminho do relatório de análise.",
    )

    args = parser.parse_args()

    input_path = (
        args.input
        if args.input
        else find_latest_comparison()
    )

    source = load_json(input_path)
    experiments = validate_report(source)

    baseline_concurrency = source.get("baseline_concurrency")

    if (
        not isinstance(baseline_concurrency, int)
        or isinstance(baseline_concurrency, bool)
        or baseline_concurrency <= 0
    ):
        raise ValueError(
            "O relatorio nao informa um baseline_concurrency valido."
        )

    analysis = analyze_experiments(
        experiments,
        baseline_concurrency,
    )

    report = {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_report": str(input_path),
        "benchmark": source.get("benchmark", "ARCSPOT AI Infrastructure"),
        "engine": experiments[0].get("engine", "N/A") if experiments else "N/A",
        "model": experiments[0].get("model", "N/A") if experiments else "N/A",
        "analysis": analysis,
    }

    output_path = args.output

    if output_path is None:
        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )
        output_path = (
            REPORTS_DIR
            / f"performance_analysis_{timestamp}.json"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print_analysis(report)

    print(f"\nRelatório de análise salvo em: {output_path}")


if __name__ == "__main__":
    main()