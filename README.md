# SymbolicInfo Q (code name Carrier)

An exact classical simulator for quantum circuits. It returns amplitudes and samples with no truncation or approximation.

This is the source code used in the paper:

> Jihyeon Yoon, *Beyond Representation: An Entropic Obstruction to Exact Classical Simulation of Quantum Circuits* (submitted to Quantum Information Processing).

For the design, the algorithms and the complexity results, see the paper.

## What the paper reports

- The simulator is exact. Its results agree with independent reference values on circuits of 20 to 1500 qubits.
- On 16 of 17 non-Clifford benchmarks it is within a factor of two of the fastest tool compared.

The benchmark circuits and reference values are distributed with the paper's supplementary material.

## Builds

| Folder | Arithmetic | Used in the paper for |
|---|---|---|
| `cpp/` | arbitrary precision (Boost.Multiprecision) | exactness and accuracy runs |
| `cpp-gpu/` | binary32, CPU backend plus WebGPU backend | all speed measurements (CPU backend, `--backend cpu`) |
| `cpp-f32/` | binary32, CPU only | CPU-only reference build of the binary32 engine |

Each folder is a separate CMake project. The top-level `cmake/` folder is shared by all three builds.

## Requirements

- C++20 compiler (tested with Apple clang on macOS 15, arm64)
- CMake >= 3.16
- Boost >= 1.74 (tested with 1.92), headers only
- `cpp-gpu` only: network access during the first configure, to download WebGPU-distribution and wgpu-native v24.0.3.1 (see `NOTICE`)

## Build

Build inside each folder. Each command builds the `carrier_qasm` executable at `<folder>/build/carrier_qasm`.

```sh
cd cpp     && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target carrier_qasm -j && cd ..
cd cpp-f32 && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target carrier_qasm -j && cd ..
cd cpp-gpu && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target carrier_qasm -j && cd ..
```

Leave out `--target carrier_qasm` to also build the examples and tests.

## Run

`carrier_qasm` reads an OpenQASM 2.0 file. It computes amplitudes `<key|psi>` (`--mode iter`) or samples measurement outcomes (`--mode shot`). Keys are written q[n-1]..q[0] or as decimal indices. Run `carrier_qasm --help` for all options.

```sh
# one amplitude, as in the paper's speed runs (binary32, CPU backend)
CARRIER_THREADS=10 cpp-gpu/build/carrier_qasm circuit.qasm --backend cpu --precision 17 \
    --mode iter --key 0101 --report-dir out/

# the same amplitude with the arbitrary-precision build
cpp/build/carrier_qasm circuit.qasm --precision 17 --mode iter --key 0101 --report-dir out/

# 1000 samples
cpp-gpu/build/carrier_qasm circuit.qasm --backend cpu --mode shot --shots 1000 --seed 1
```

Each run writes `README.md` and `result.csv` (plus `counts.csv` in shot mode) to the report directory. Use `--no-report` to skip these files.

## License

PolyForm Noncommercial License 1.0.0 (see `LICENSE`). This is a source-available license, not an OSI-approved open-source license. You may use, modify and share this software for noncommercial purposes, including academic research. For commercial use, contact the author for a separate license: somehowme@gmail.com

Required Notice: Copyright 2026 Jihyeon Yoon

## Citation

If you use this software, please cite the paper above. Machine-readable metadata is in `CITATION.cff`.
