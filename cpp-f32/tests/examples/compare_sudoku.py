import json, math, pathlib, subprocess, sys
exe, fixture = sys.argv[1:3]
run = subprocess.run([exe] + sys.argv[3:], text=True, capture_output=True, timeout=90)
if run.returncode == 77:
    print(run.stderr)
    sys.exit(77)
assert run.returncode == 0, run.stderr
actual, expected = json.loads(run.stdout), json.loads(pathlib.Path(fixture).read_text())
assert actual['generation'] == expected['generation'], 'SplitMix64 puzzle generation differs'
maximum = 0.0
for a, e in zip(actual['circuits'], expected['circuits'], strict=True):
    for key in ['n', 'base', 'clues', 'qubits', 'choices', 'costs', 'samples']:
        assert a[key] == e[key], (key, a[key], e[key])
    assert len(a['terms']) == len(e['terms'])
    for (am, av), (em, ev) in zip(a['terms'], e['terms'], strict=True):
        assert am == em and math.isclose(av, ev, abs_tol=2e-6)
    assert abs(a['uniform'] - e['uniform']) < 2e-5
    for av, ev in zip(a['amplitudes'], e['amplitudes'], strict=True):
        error = abs(complex(*av) - complex(*ev))
        maximum = max(maximum, error)
        assert error < 2e-5, (av, ev, error)
if len(sys.argv) > 3:
    assert actual['gpu_dispatches'] > 0, 'GPU test did not dispatch'
print(f'Rust Sudoku differential passed: 18 generated grids, sparse costs, domain mixer amplitudes, DD/Walsh seeded histograms; max amplitude error={maximum:.3g}')
