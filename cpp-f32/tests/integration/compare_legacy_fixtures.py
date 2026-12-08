"""Saved Qiskit fixtures: no Rust, Cargo or Qiskit installation is required."""
import json
from decimal import Decimal, localcontext
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1] / 'fixtures' / 'legacy'
cases = json.loads((root / 'gates.json').read_text(), parse_float=str)['cases']
cases += json.loads((root / 'circuits.json').read_text(), parse_float=str)
lines = []
for case in cases:
    gates = []
    for gate in case.get('gates', [case]):
        gates.append(gate)
        # The saved Rust fixtures prescribe SU(2) u2/u3, while C++ keeps the
        # conventional U2/U3 matrices. Apply that documented phase explicitly;
        # never estimate a phase from observed/reference amplitudes.
        if gate['name'] in ('u2', 'u3'):
            angles = gate['angles'][-2:]
            with localcontext() as context:
                context.prec = 110
                phase = -(Decimal(str(angles[0])) + Decimal(str(angles[1]))) / 2
            gates.append(dict(name='gphase', qubits=[], angles=[str(phase)]))
    tokens = [str(case['bits']), str(len(gates))]
    tokens += [str(v) for z in case['input'] for v in z]
    for gate in gates:
        tokens += [gate['name'], str(len(gate['qubits'])), str(len(gate['angles']))]
        tokens += [str(v) for v in gate['qubits'] + gate['angles']]
    lines.append(' '.join(tokens))
result = subprocess.run([sys.argv[1]], input='\n'.join(lines)+'\n', capture_output=True, text=True, timeout=120)
if result.returncode:
    raise RuntimeError(result.stderr)
rows = result.stdout.splitlines()
assert len(rows) == len(cases), (len(rows), len(cases))
checks = 0
maximum_error = Decimal(0)
with localcontext() as context:
    context.prec = 110
    for index, (case, row) in enumerate(zip(cases, rows)):
        observed = [Decimal(v) for v in row.split()]
        expected = [Decimal(str(v)) for z in case['expected'] for v in z]
        assert len(observed) == len(expected)
        # Historical fixtures were generated with binary64 Qiskit, not Boost.
        for actual, reference in zip(observed, expected):
            maximum_error = max(maximum_error, abs(actual-reference))
            assert abs(actual-reference) < Decimal('2e-5'), (index, actual, reference)
            checks += 1
print(f'{len(cases)} saved Qiskit cases, {checks} real/imaginary components passed; max absolute error={maximum_error}')
