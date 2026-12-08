"""Compare seeded streaming results across serial and hardware-sized execution."""
import os
import subprocess
import sys

executable = sys.argv[1]
for qubits, depth, shots, seed in [(4, 6, 100, 42), (3, 5, 80, 123), (1, 3, 30, 7), (8, 10, 1000, 42), (200, 3, 96, 42)]:
    reference = None
    for workers in ["1", "2", None]:
        env = dict(os.environ)
        env.pop("CARRIER_THREADS", None)
        if workers is not None:
            env["CARRIER_THREADS"] = workers
        run = subprocess.run(
            [executable, "--qubits", str(qubits), "--depth", str(depth),
             "--shots", str(shots), "--seed", str(seed)],
            env=env, check=True, capture_output=True, text=True, timeout=120)
        lines = run.stdout.splitlines()
        streamed = [line for line in lines if line.startswith("shot ")]
        assert len(streamed) == shots
        histogram = lines[lines.index("bitstring count") + 1:]
        assert sum(int(row.split()[1]) for row in histogram) == shots
        actual = streamed, histogram
        if reference is None:
            reference = actual
        else:
            assert actual == reference, (qubits, depth, workers)
print("5 circuits: serial / 2 workers / hardware workers produce identical shot streams and counts")
