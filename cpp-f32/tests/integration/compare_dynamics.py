"""Compare C++ session dynamics against Python with float32 error bounds."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'legacy' / 'python'))
from carrier import CPTCarrier, set_precision
from mpmath import mp


def run(binary, period, gamma, gain, iterate):
    phase = '0.2345678901234567890123456789'
    source = CPTCarrier(T=period, gamma=gamma, gain=gain, phase=phase)
    source.tag = 12345
    lines = [f'{period} 3.5 {gamma} 10 2 {" ".join(map(str, gain))} {phase} 12345']
    expected = []

    def dump():
        lines.append('dump')
        expected.extend([source.n, source.phase_raw(), source.read(), source.tag,
                         *source.invariants(), *source.state])

    dump()
    for count in (1, 3, 9):
        source.step(count, iterate=iterate)
        lines.append(f'step {count} {int(iterate)}')
        dump()
    source.write('1.1234567890123456789')
    lines.append('write 1.1234567890123456789')
    source.write_register(23); lines.append('add 23'); dump()
    source.step(2, iterate=iterate); lines.append(f'step 2 {int(iterate)}'); dump()
    # Graceful deletion has its own non-AGC path in the Python implementation.
    # Exercise the original non-AGC close path with a finite budget. Some parameter
    # families do not reach the threshold within the legacy million-cycle cap.
    damping = CPTCarrier(T=period, gamma='0.9', gain=gain)
    coordinates = source._materialize(source.phase_raw(), source.tag, source.amplitude())
    amplitude, count = source.amplitude(), 0
    while amplitude > mp.mpf('0.8') * source.amplitude() and count < 128:
        coordinates = source._cycle(coordinates, damping.design)
        amplitude, _, _ = source._observe(coordinates)
        count += 1
    lines.append('close 0.9 0.8 128')
    result = subprocess.run([str(binary)], input='\n'.join(lines)+'\n', text=True,
                            capture_output=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr)
    actual = result.stdout.splitlines()
    if gain == (1, 0, 0, 0):
        assert actual[-1] == f'closed {count}', (actual[-1], count)
    else:
        # Non-AGC asymmetric damping is unstable over long runs. Binary32 can
        # cross the stopping threshold at a different cycle than 90-digit math.
        # Still require actual closure within the requested work budget; all
        # ordinary evolution/state values below retain numerical oracle checks.
        assert actual[-1].startswith('closed ')
        assert 1 <= int(actual[-1].split()[1]) <= 128
    assert len(actual)-1 == len(expected)
    for index, (text, reference) in enumerate(zip(actual[:-1], expected)):
        value = mp.mpf(text)
        tolerance = mp.mpf('2e-4') * max(1, abs(reference))
        # Phase is circular; pi and -pi encode the same point.
        delta = abs(value-reference)
        if index % 10 in (1, 2):
            delta = min(delta, abs(delta-2*mp.pi))
        assert delta < tolerance, (period, gamma, gain, iterate, index, text, reference, delta)


if __name__ == '__main__':
    set_precision(90)
    binary = Path(sys.argv[1]).resolve()
    count = 0
    for period in ('8', '64', '64.5'):
        for gamma, gain in (('1', (1, 0, 0, 0)), ('0.9', (1, 0, 0, 0)),
                            ('1', (1, 0, 1, 0)), ('1.01', (1, 0, 0, 0))):
            for iterate in (False, True):
                run(binary, period, gamma, gain, iterate)
                count += 1
    print(f'{count} Python/C++ dynamics cases passed with float32 error bounds')
