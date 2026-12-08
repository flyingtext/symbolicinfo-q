#!/usr/bin/env python3
"""Bounded, reproducible GCC PGO training with optional OFF/IPO comparison.

Builds stay in one directory so GCC profile object paths remain valid. Tests
train independent numeric paths; seeded demos verify outputs after profile use.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build', type=Path)
parser.add_argument('--jobs', type=int, default=4)
parser.add_argument('--native', action='store_true', help='tune code generation for this CPU')
parser.add_argument('--evaluate', action='store_true', help='also measure OFF and IPO before training')
parser.add_argument('--repeats', type=int, default=3)
parser.add_argument('--webgpu', choices=['ON', 'OFF'], default='ON')
args = parser.parse_args()
if args.jobs < 1 or args.repeats < 1:
    parser.error('--jobs and --repeats must be positive')
source = Path(__file__).resolve().parents[4]
build = (args.build or source / 'build-pgo').resolve()
profiles = build / 'profiles'
environment = dict(os.environ)
# Keep GPU selection explicit in training, including headless drivers.
is_gpu = (source / 'cmake/WebGPU.cmake').exists()
is_float = (source / 'examples/sudoku_demo.cpp').exists()

def run(*command, **kwargs):
    return subprocess.run([str(part) for part in command], check=True, env=environment, **kwargs)

def configure(mode, ipo):
    command = ['cmake', '-S', source, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
               '-DBUILD_TESTING=ON', f'-DCARRIER_IPO={ipo}', f'-DCARRIER_NATIVE={"ON" if args.native else "OFF"}',
               f'-DCARRIER_PGO={mode}', f'-DCARRIER_PROFILE_DIR={profiles}']
    if is_float:
        command.append('-DCARRIER_FMA=OFF')
    if is_gpu:
        command.append(f'-DCARRIER_WEBGPU={args.webgpu}')
    run(*command)
    run('cmake', '--build', build, '-j', args.jobs)

workloads = [(['random_circuit', '--qubits', '8', '--depth', '10', '--shots', '32', '--seed', '42'], (0,))]
if is_float:
    workloads += [(['random_circuit_iter', '--qubits', '12', '--depth', '8', '--limit', '8', '--seed', '42'], (0,)),
                  (['sudoku_demo', '--size', '36', '--blanks', '600', '--seed', '42', '--no-live',
                    '--max-search-nodes', '8', '--proposal-rounds', '4'], (0, 1))]

if is_gpu and args.webgpu == 'ON':
    workloads.append((['random_circuit_iter', '--qubits', '30', '--depth', '10', '--limit', '33', '--seed', '42', '--backend', 'webgpu'], (0,)))
workloads += [(['random_tsp', '--cities', '40', '--iterations', '3', '--solver', mode], (0,)) for mode in ['classical','qaoa','hybrid']]
workloads += [(['random_vrp', '--customers', '40', '--vehicles', '5', '--iterations', '3', '--solver', mode], (0,)) for mode in ['classical','qaoa','hybrid']]

def stable(text):
    # Demo progress has wall-clock fields; preserve all other seeded output.
    return re.sub(r'\b(?:\w*elapsed\w*|\w*_ms|\w*_s|ms)\s*[=:]\s*[0-9.e+-]+(?:ms|s)?', '<time>', text)

def measure(repeats=None):
    outputs, measurements = [], []
    for command, allowed in workloads:
        times = []
        expected = None
        for _ in range(args.repeats if repeats is None else repeats):
            start = time.perf_counter()
            result = subprocess.run([str(build / command[0]), *command[1:]], env=environment,
                                    text=True, capture_output=True, timeout=120)
            times.append(time.perf_counter() - start)
            if result.returncode not in allowed:
                raise RuntimeError(f'{command} failed: {result.stderr}')
            if command[0] == 'sudoku_demo' and result.returncode == 1 and not re.search(r'\bsearch_nodes=8\b', result.stdout):
                raise RuntimeError(f'Sudoku did not reach the requested search budget: {result.stderr}')
            actual = (result.returncode, stable(result.stdout))
            if expected is not None and actual != expected:
                raise RuntimeError(f'Non-reproducible demo output: {command}')
            expected = actual
        outputs.append(expected)
        measurements.append({'command': command, 'seconds': times, 'median_seconds': statistics.median(times)})
    return outputs, measurements

reference = None
report = {}
if args.evaluate:
    for label, ipo in [('OFF', 'OFF'), ('IPO', 'ON')]:
        configure('OFF', ipo)
        run('ctest', '--test-dir', build, '--output-on-failure', '-j1')
        outputs, report[label] = measure()
        if reference is not None and outputs != reference:
            raise RuntimeError('IPO changed seeded demo output')
        reference = outputs
        (build / 'pgo-report.json').write_text(json.dumps(report, indent=2) + '\n')
# Delete only profiles produced in this explicitly selected build directory.
for profile in profiles.rglob('*.gcda'):
    profile.unlink()
configure('GENERATE', 'ON')
run('ctest', '--test-dir', build, '--output-on-failure', '-j1')
for example in ('carrier_example', 'session_example', 'quantum_example', 'fourier_example'):
    run(build / example, stdout=subprocess.DEVNULL, timeout=120)
# This bridge is otherwise exercised only when optional Qiskit is installed.
run(build / 'quantum_bridge', input='h 1 0\nrx 1 1 0.3\ncx 2 0\n',
    text=True, stdout=subprocess.DEVNULL, timeout=120)
outputs, _ = measure(1)
if reference is not None and outputs != reference:
    raise RuntimeError('Instrumented build changed seeded demo output')
reference = outputs
if not list(profiles.rglob('*.gcda')):
    raise RuntimeError('No GCC profiles were generated')
configure('USE', 'ON')
run('ctest', '--test-dir', build, '--output-on-failure', '-j1')
outputs, report['IPO+PGO'] = measure()
if outputs != reference:
    raise RuntimeError('PGO changed seeded demo output')
report['profile_files'] = len(list(profiles.rglob('*.gcda')))
report['build_jobs'] = args.jobs
(build / 'pgo-report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
