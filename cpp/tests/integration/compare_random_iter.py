"""Independent SplitMix64/float32 circuit oracle and small state-vector validation."""
import cmath
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())
mask = (1 << 64) - 1

def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]

def circuit(n, depth, seed, controls):
    state = seed
    def next_word():
        nonlocal state
        state = (state + 0x9e3779b97f4a7c15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        return z ^ (z >> 31)
    def pick(n):
        threshold = ((-n) & mask) % n
        while True:
            x = next_word()
            if x >= threshold:
                return x % n
    def angle():
        return f32(f32(f32(f32(next_word() >> 40) / 16777216) * 2 - 1) * f32(math.pi))
    gates = []
    def add(name, targets, angles):
        gates.append(dict(name=name, targets=targets, angle_bits=[struct.unpack('<I', struct.pack('<f', a))[0] for a in angles]))
    for layer in range(depth):
        for q in range(n):
            name = ['h', 'rx', 'ry', 'rz'][pick(4)]
            add(name, [q], [] if name == 'h' else [angle()])
        wires = list(range(n))
        for i in range(n - 1, 0, -1):
            j = pick(i + 1)
            wires[i], wires[j] = wires[j], wires[i]
        start = 0
        while n - start >= 2:
            choice = pick(min(controls, n - start - 1) + 3)
            name = ['cx', 'cz', 'cp', 'rzz', 'ccx', 'c3x', 'c4x'][choice]
            width = 2 if choice <= 3 else choice - 1
            add(name, wires[start:start + width], [angle()] if name in ('cp', 'rzz') else [])
            start += width
    return gates

def statevector(n, gates):
    values = [0j] * (1 << n)
    values[0] = 1
    for g in gates:
        name, targets = g['name'], g['targets']
        angles = [struct.unpack('<f', struct.pack('<I', b))[0] for b in g['angle_bits']]
        if len(targets) == 1:
            q = targets[0]
            if name == 'h':
                a, b, c, d = [1 / math.sqrt(2)] * 3 + [-1 / math.sqrt(2)]
            else:
                theta = angles[0]
                co, si = math.cos(theta / 2), math.sin(theta / 2)
                a, b, c, d = {'rx': (co, -1j * si, -1j * si, co),
                              'ry': (co, -si, si, co),
                              'rz': (cmath.exp(-0.5j * theta), 0, 0, cmath.exp(0.5j * theta))}[name]
            for key in range(1 << n):
                if key & (1 << q):
                    continue
                other = key | (1 << q)
                x, y = values[key], values[other]
                values[key], values[other] = a * x + b * y, c * x + d * y
        elif name in ('cx', 'ccx', 'c3x', 'c4x'):
            required = sum(1 << q for q in targets[:-1])
            flip = 1 << targets[-1]
            for key in range(1 << n):
                if key & required == required and not key & flip:
                    values[key], values[key | flip] = values[key | flip], values[key]
        else:
            for key in range(1 << n):
                a, b = ((key >> q) & 1 for q in targets)
                if name == 'rzz':
                    values[key] *= cmath.exp((-0.5j if a == b else 0.5j) * angles[0])
                elif a and b:
                    values[key] *= -1 if name == 'cz' else cmath.exp(1j * angles[0])
    return values

pattern = re.compile(r'key=(\d+) amplitude=\(([^()]+)i\) probability=(\S+)')
with tempfile.TemporaryDirectory(prefix='carrier-iter-test-') as tmp:
    for n, depth, seed, controls in [(1, 0, 42, 1), (1, 5, 0, 1), (3, 2, 42, 1), (6, 3, 123, 4)]:
        path = Path(tmp) / 'circuit.json'
        args = [exe, '--qubits', str(n), '--depth', str(depth), '--seed', str(seed), '--max-controls', str(controls), '--limit', '-1', '--dump-circuit', str(path)]
        p = subprocess.run(args, check=True, capture_output=True, text=True, timeout=60)
        expected_gates = circuit(n, depth, seed, controls)
        assert json.loads(path.read_text())['gates'] == expected_gates
        expected = statevector(n, expected_gates)
        rows = pattern.findall(p.stdout)
        assert len(rows) == 1 << n
        for index, (key, amplitude, probability) in enumerate(rows):
            assert int(key) == index
            value = complex(amplitude + 'j')
            assert abs(value - expected[index]) <= 1e-12, (n, key, value, expected[index])
            assert abs(float(probability) - abs(value)**2) <= 1e-12
        assert 'first_result_s=' in p.stderr
    path = Path(tmp) / 'large.json'
    p = subprocess.run([exe, '--qubits', '30', '--depth', '10', '--limit', '0', '--dump-circuit', str(path)], check=True, capture_output=True, text=True, timeout=10)
    gates = json.loads(path.read_text())['gates']
    assert gates == circuit(30, 10, 42, 1) and len(gates) == 450
    assert 'circuit_compile_s=' not in p.stderr and not p.stdout
    p = subprocess.run([exe, '--qubits', '3', '--depth', '0', '--key', '7', '--key', '0', '--key', '7'], check=True, capture_output=True, text=True, timeout=10)
    assert [int(row[0]) for row in pattern.findall(p.stdout)] == [7, 0, 7]
    for bad in [['--qubits', '0'], ['--limit', '-2'], ['--qubits', '1', '--limit', '3'], ['--qubits', '1', '--key', '2'], ['--limit', '1', '--key', '0'], ['--seed', str(1 << 64)], ['--threads', '0']]:
        p = subprocess.run([exe] + bad, capture_output=True, text=True, timeout=10)
        assert p.returncode != 0, bad
print('Rust-compatible gate stream/angle bits, 4 independent state vectors, key iteration and invalid arguments passed')
