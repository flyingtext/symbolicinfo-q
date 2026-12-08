"""Deterministic differential cases against the existing Python CarrierMap.

Integer-only cases compare both visible results and the complete packed payload.
High precision real/complex accuracy is checked in the C++ numeric tests instead.
"""
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)  # Local generated packed payloads exceed 4,300 digits.
sys.path.insert(0, str(ROOT / 'legacy' / 'python'))
from carrier import CarrierMap  # noqa: E402


def case(executable, seed, width, components, lower=0):
    rng = random.Random(seed)
    mapping = CarrierMap(kw=width, cw=512, K=components, klo=lower)
    commands = [f'{width} 512 {components} {lower}']
    expected = []

    def dump():
        commands.append('dump')
        expected.extend(f'item {k} {v}' for k, v in sorted(mapping.items()))
        expected.append(f'payload {mapping.payload}')

    for key in range(lower, lower + 24):
        value = (1 << 300) + 1 if key == lower else rng.randint(-10000, 10000)
        mapping[key] = value
        commands.append(f'set {key} {value}')
    dump()
    for step in range(70):
        kind = rng.choice(('flip', 'swap', 'mod', 'mod', 'compile'))
        if kind == 'flip':
            target = rng.randrange(4)
            control = rng.choice((0, 1 << ((target + 1) % 4), 15 ^ (1 << target)))
            mapping.flip(target, control)
            commands.append(f'flip {target} {control}')
        elif kind == 'swap':
            first, second = rng.sample(range(4), 2)
            control = rng.choice((0, 15 ^ (1 << first) ^ (1 << second)))
            mapping.swap(first, second, control)
            commands.append(f'swap {first} {second} {control}')
        elif kind == 'mod':
            pred = rng.choice(('par', 'sub', 'rng', 'mod', 'all'))
            a, b = rng.randrange(16), rng.randrange(2)
            if pred == 'sub':
                b = rng.randrange(16) & a
            elif pred == 'rng':
                a, b = sorted((rng.randrange(-8, 32), rng.randrange(-8, 32)))
            elif pred == 'mod':
                a, b = rng.choice((-5, -3, 2, 7)), rng.randrange(-3, 3)
            operation = rng.choice(('+', '-', '*'))
            value = rng.randrange(-3, 4)
            predicate = {'par': mapping.parity, 'sub': mapping.subcube,
                         'rng': mapping.between, 'mod': mapping.modulo,
                         'all': lambda *_: mapping.every()}[pred](a, b)
            mapping.modulate(predicate, value, op=operation)
            commands.append(f'mod {pred} {a} {b} {operation} {value}')
        else:
            commands.append('compile')
        if step % 10 == 0:
            mapping.index(); commands.append('index'); dump()
            for key, value in mapping.items():
                commands.append(f'get {key}')
                expected.append(f'get {key} {value}')
            mapping.compact(); commands.append('compact')
    dump()
    if lower == 0:
        mapping.flush(); commands.append('flush'); dump()
    result = subprocess.run([str(executable)], input='\n'.join(commands) + '\n',
                            text=True, capture_output=True, timeout=15)
    if result.returncode:
        raise AssertionError(f'{seed=}, {width=}, {components=}: {result.stderr}')
    actual = result.stdout.splitlines()
    if actual != expected:
        mismatch = next((i for i, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]),
                        min(len(actual), len(expected)))
        raise AssertionError(f'{seed=}, {width=}, {components=}, {lower=}, line {mismatch}: '
                             f'{actual[mismatch:mismatch+1]} != {expected[mismatch:mismatch+1]}')


if __name__ == '__main__':
    binary = Path(sys.argv[1]).resolve()
    count = 0
    for width in (0, 8):
        for components in (1, 2):
            for seed in range(12):
                case(binary, seed, width, components)
                count += 1
            case(binary, 100, width, components, lower=-8)
            count += 1
    print(f'{count} Python/C++ differential cases passed')
