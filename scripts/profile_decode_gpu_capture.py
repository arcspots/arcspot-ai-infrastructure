#!/usr/bin/env python3
"""Capture flushed GPU samples around the existing fixed-output native benchmark.

Standard library only. Runs finite, individual nvidia-smi queries in a background
thread, flushes each complete CSV row, and joins the sampler before reporting.
Does not start WPR or modify the inference server. This is an instrumented run.
"""

import argparse
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse


GPU_FIELDS = (
    'timestamp', 'name', 'pstate', 'utilization.gpu', 'utilization.memory',
    'memory.used', 'memory.total', 'temperature.gpu',
    'clocks.current.graphics', 'clocks.current.memory',
)
CSV_FIELDS = (
    'query_started_utc', 'query_finished_utc', 'query_duration_ms',
    'timestamp_local', 'gpu_name', 'pstate', 'gpu_util_percent',
    'memory_controller_util_percent', 'memory_used_mib', 'memory_total_mib',
    'temperature_c', 'graphics_clock_mhz', 'memory_clock_mhz',
)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                              allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def backend_identity(port, expected_threads):
    if os.name != 'nt':
        return {'status': 'not_available_on_this_platform', 'pid': None}
    command = (
        "$ErrorActionPreference='Stop';"
        "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false);"
        f"$owners=@(Get-NetTCPConnection -LocalPort {port} -State Listen | "
        "Select-Object -ExpandProperty OwningProcess -Unique);"
        "if($owners.Count -ne 1){throw 'Expected one listener PID'};"
        "$p=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$owners[0]);"
        "[pscustomobject]@{pid=$p.ProcessId;name=$p.Name;"
        "creation_utc=$p.CreationDate.ToUniversalTime().ToString('o');"
        "command_line=$p.CommandLine}|ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
        capture_output=True, encoding='utf-8-sig', errors='replace', timeout=20,
    )
    if result.returncode:
        raise RuntimeError('Cannot identify backend: ' + result.stderr.strip())
    identity = json.loads(result.stdout.strip())
    if (identity.get('name', '').lower() != 'llama.exe' or
            not re.search(r'--threads\s+' + str(expected_threads) + r'(?:\s|$)',
                          identity.get('command_line', ''))):
        raise RuntimeError('Listener does not confirm the expected llama.exe thread count')
    identity.update(status='verified', checked_utc=now())
    return identity


def sample_gpu(args, directory, stop, ready, state):
    command = [args.nvidia_smi, '-i', str(args.gpu_index),
               '--query-gpu=' + ','.join(GPU_FIELDS), '--format=csv,noheader,nounits']
    with (directory / 'gpu.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        handle.flush()
        while not stop.is_set():
            started = now()
            clock = time.perf_counter()
            try:
                result = subprocess.run(command, capture_output=True, text=True,
                                        timeout=10)
                finished = now()
                duration = (time.perf_counter() - clock) * 1000
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or result.stdout.strip())
                rows = list(csv.reader(result.stdout.strip().splitlines(), skipinitialspace=True))
                if len(rows) != 1 or len(rows[0]) != len(GPU_FIELDS):
                    raise ValueError('GPU query did not return exactly one complete row')
                writer.writerow([started, finished, round(duration, 3), *rows[0]])
                handle.flush()
                state['samples'] += 1
            except Exception as error:
                state['errors'].append({'timestamp_utc': now(), 'error': str(error)})
            finally:
                ready.set()
            stop.wait(max(0, args.interval - (time.perf_counter() - clock)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-url', default='http://127.0.0.1:9931')
    parser.add_argument('--expected-threads', type=int, default=2)
    parser.add_argument('--requests', type=int, default=12)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--interval', type=float, default=1)
    parser.add_argument('--idle-seconds', type=float, default=3)
    parser.add_argument('--max-benchmark-seconds', type=float, default=150)
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--output-dir', default='results/gpu_correlated_capture')
    parser.add_argument('--benchmark', default=str(Path(__file__).with_name('profile_native_decode_fixed.py')))
    parser.add_argument('--nvidia-smi', default=shutil.which('nvidia-smi.exe') or shutil.which('nvidia-smi'))
    args = parser.parse_args(argv)
    parsed = urllib.parse.urlsplit(args.native_url)
    if (parsed.scheme not in ('http', 'https') or parsed.hostname not in ('127.0.0.1', 'localhost', '::1')
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment
            or parsed.username is not None or parsed.password is not None):
        parser.error('Use a local base URL, e.g. http://127.0.0.1:9931')
    if (args.requests < 4 or args.tokens < 2 or args.expected_threads < 1 or args.gpu_index < 0
            or not math.isfinite(args.interval) or args.interval < .1
            or not math.isfinite(args.idle_seconds) or args.idle_seconds < 0
            or not math.isfinite(args.max_benchmark_seconds) or args.max_benchmark_seconds <= 0):
        parser.error('Invalid counts, interval, idle time or benchmark time limit')
    if not args.nvidia_smi or not Path(args.nvidia_smi).is_file():
        parser.error('nvidia-smi executable was not found')
    if not Path(args.benchmark).is_file():
        parser.error('Keep this script next to profile_native_decode_fixed.py, or use --benchmark')
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    before = backend_identity(port, args.expected_threads)
    directory = Path(args.output_dir).resolve() / dt.datetime.now(dt.timezone.utc).strftime('gpu-%Y%m%d-%H%M%S-%f')
    directory.mkdir(parents=True, exist_ok=False)
    record = {'schema_version': '1.0', 'status': 'running', 'started_utc': now(),
              'configuration': vars(args), 'backend_before': before,
              'local_utc_offset_minutes': dt.datetime.now().astimezone().utcoffset().total_seconds() / 60,
              'notes': ['Finite GPU queries; every complete CSV row is flushed immediately.',
                        'GPU utilization is device-wide; queries add monitoring work.',
                        'Use embedded benchmark case windows to select measured GPU samples.']}
    write_json(directory / 'capture.json', record)
    print('Capture directory:', directory, flush=True)
    stop, ready = threading.Event(), threading.Event()
    state = {'samples': 0, 'errors': []}
    worker = threading.Thread(target=sample_gpu, args=(args, directory, stop, ready, state), daemon=True)
    exit_code = 0
    worker.start()
    try:
        if not ready.wait(12) or not state['samples']:
            raise RuntimeError('No initial complete GPU sample; inspect capture.json')
        time.sleep(args.idle_seconds)
        command = [sys.executable, args.benchmark, '--native-url', args.native_url,
                   '--concurrencies', '1', '4', '--tokens', str(args.tokens),
                   '--requests', str(args.requests), '--warmup', '2', '--repeats', '1',
                   '--output-dir', str(directory / 'benchmark')]
        record['benchmark_command'] = command
        record['benchmark_started_utc'] = now()
        write_json(directory / 'capture.json', record)
        print('Collecting GPU samples while C1 and C4 run; normally about one minute...', flush=True)
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=args.max_benchmark_seconds)
        except subprocess.TimeoutExpired as error:
            (directory / 'benchmark.log').write_text(
                (error.stdout or b'').decode(errors='replace') if isinstance(error.stdout, bytes)
                else (error.stdout or ''), encoding='utf-8')
            raise RuntimeError('Benchmark exceeded the capture time limit') from error
        record['benchmark_finished_utc'] = now()
        record['benchmark_exit_code'] = result.returncode
        (directory / 'benchmark.log').write_text(result.stdout + result.stderr, encoding='utf-8')
        print(result.stdout, end='', flush=True)
        if result.returncode:
            raise RuntimeError('Benchmark failed; inspect benchmark.log and its experiment.json')
        time.sleep(args.idle_seconds)
        after = backend_identity(port, args.expected_threads)
        record['backend_after'] = after
        if before.get('status') == 'verified' and (
                before['pid'] != after.get('pid') or before['creation_utc'] != after.get('creation_utc')):
            raise RuntimeError('Backend identity changed during capture')
        record['status'] = 'completed'
    except KeyboardInterrupt:
        record['status'] = 'interrupted'
        exit_code = 130
    except Exception as error:
        record['status'] = 'failed'
        record['error'] = str(error)
        print('ERROR:', error, flush=True)
        exit_code = 1
    finally:
        stop.set()
        worker.join(12)
        record.update(finished_utc=now(), gpu_samples=state['samples'], gpu_errors=state['errors'])
        if worker.is_alive() or state['errors']:
            record['status'] = 'failed'
            record.setdefault('error', 'GPU collector reported incomplete sampling')
            exit_code = exit_code or 1
        write_json(directory / 'capture.json', record)
        print(f"Capture {record['status']}: {state['samples']} complete GPU samples, "
              f"{len(state['errors'])} collector errors.", flush=True)
        print('Reports saved in', directory, flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
