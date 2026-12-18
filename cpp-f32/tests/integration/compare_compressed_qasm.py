"""Small, independent complex128 oracle for exact QASM output probabilities."""
import cmath
import csv
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def verify(width, gates):
    state = [1 + 0j] + [0j] * ((1 << width) - 1)
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{width}];', f'creg c[{width}];']
    for name, wires, angle in gates:
        args = ','.join(f'q[{wire}]' for wire in wires)
        param = '' if angle is None else f'({angle:.16f})'
        lines.append(f'{name}{param} {args};')
        target = 1 << wires[-1]
        controls = sum(1 << q for q in wires[:-1])
        for k in range(len(state)):
            if k & target or k & controls != controls:
                continue
            a, b = state[k], state[k | target]
            if name == 'h':
                a, b = (a + b) / math.sqrt(2), (a - b) / math.sqrt(2)
            elif name in ('u1', 'cu1'):
                b *= cmath.exp(1j * angle)
            elif name == 'ry':
                c, s = math.cos(angle / 2), math.sin(angle / 2)
                a, b = c * a - s * b, s * a + c * b
            else:
                assert name in ('x', 'cx', 'mcx')
                a, b = b, a
            state[k], state[k | target] = a, b
    lines.append('measure q -> c;')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'input.qasm'
        path.write_text('\n'.join(lines), encoding='ascii')
        subprocess.run([sys.argv[1], str(path), '--shots', '0', '--probabilities', '-q'],
                       cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        with (path.parent / 'counts.csv').open() as f:
            actual = {int(r['outcome'], 2): float(r['probability']) for r in csv.DictReader(f)}
    for key, amplitude in enumerate(state):
        expected = abs(amplitude) ** 2
        if not math.isclose(actual.get(key, 0), expected, abs_tol=2e-6, rel_tol=2e-5):
            raise AssertionError((key, expected, actual.get(key)))
    return actual


tiny = verify(1, [('ry', [0], 0.001)])
assert math.isclose(tiny[1], math.sin(0.0005) ** 2, rel_tol=1e-5)
for width in (2, 5):
    verify(width, [('h', [0], None)] + [('cx', [0, i], None) for i in range(1, width)])

rng = random.Random(42)
for _ in range(4):
    gates = [('h', [i], None) for i in range(4)]
    for _ in range(15):
        gates.append(('mcx', rng.sample(range(5), 4), None))
        gates.append(('x', [rng.randrange(5)], None))
        gates.append(('cu1', rng.sample(range(5), 2), rng.uniform(-3, 3)))
    verify(5, gates + [('h', [i], None) for i in range(5)])

qft = []
for i in reversed(range(4)):
    qft.append(('h', [i], None))
    for j in reversed(range(i)):
        qft.append(('cu1', [j, i], math.pi / (1 << (i - j))))
inverse = [(g, w, -a if a is not None else None) for g, w, a in reversed(qft)]
verify(4, [('x', [2], None)] + qft + inverse)
verify(1, [('h', [0], None)] + [('u1', [0], 0.001)] * 1024 + [('h', [0], None)])
