"""Independent matrix/phase oracle. Optional dependency: qiskit==2.2.3.
Run with the C++ quantum_bridge executable; compares entries, not up to phase.
"""
import subprocess
import sys
import numpy as np
from qiskit.circuit.library import get_standard_gate_name_mapping, MCXGate, IGate, UGate, GlobalPhaseGate
from qiskit.quantum_info import Operator

names = '''id u0 u u1 u2 u3 p x y z h s sdg t tdg sx sxdg rx ry rz r
cx cy cz ch cp cu1 cu3 cu crx cry crz csx swap iswap dcx ecr rxx ryy rzz rzx
xx_plus_yy xx_minus_yy ccx ccz cswap rccx rc3x c3x c3sqrtx c4x cs csdg'''.split()
references = get_standard_gate_name_mapping()
aliases = {'rc3x': 'rcccx', 'c3sqrtx': 'c3sx', 'CX': 'cx', 'phase': 'p', 'cphase': 'cp'}
requests, matrices, labels = [], [], []
for name in names + ['CX', 'phase', 'cphase', 'U', 'gphase']:
    for angle in [0.0, 0.371, -1.237]:
        if name in ['c3x', 'c4x']:
            reference = MCXGate(3 if name == 'c3x' else 4)
        elif name == 'u0':
            reference = IGate()
        elif name == 'U':
            reference = UGate(angle, angle+0.29, angle-0.53)
        elif name == 'gphase':
            reference = GlobalPhaseGate(angle)
        else:
            template = references[aliases.get(name, name)]
            values = [angle + i*0.29 for i in range(len(template.params))]
            reference = template.base_class(*values)
        parameters = [float(p) for p in reference.params]
        if name == 'u0':
            parameters = [angle]
        expected = Operator(reference).data
        if name == 'U':
            expected = np.exp(1j*angle/2)*expected
        nq = reference.num_qubits
        requests.append(' '.join([name, str(nq), str(len(parameters)), *map(repr, parameters)]))
        matrices.append(expected)
        labels.append((name, angle))
result = subprocess.run([sys.argv[1]], input='\n'.join(requests)+'\n', text=True,
                        capture_output=True, check=True, timeout=120)
lines = result.stdout.splitlines()
assert len(lines) == len(matrices)
for label, line, expected in zip(labels, lines, matrices):
    fields = line.split()
    dim = int(fields[0])
    parts = np.array([float(x) for x in fields[1:]]).reshape(-1, 2)
    actual = (parts[:, 0] + 1j*parts[:, 1]).reshape(dim, dim)
    error = np.max(np.abs(actual-expected))
    assert error < 2e-14, (label, error, actual, expected)
print(f'{len(matrices)} Qiskit matrix/phase comparisons passed (53 gates + aliases/built-ins)')
