# SymbolicInfo Q (code name Carrier)

An exact classical simulator for quantum circuits. This is the source code used in the paper:

> Jihyeon Yoon, *Robust exact classical simulation of quantum circuits by switching representations along path-branching structure* (submitted to Quantum Information Processing).

For design and algorithms, see the paper.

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

`carrier_qasm` reads an OpenQASM 2.0 file and computes amplitudes `<key|psi>` (`--mode iter`) or samples measurement outcomes (`--mode shot`). Keys are written q[n-1]..q[0] or as decimal indices. Run `carrier_qasm --help` for all options.

```sh
# one amplitude, as in the paper's speed runs (binary32, CPU backend)
CARRIER_THREADS=10 cpp-gpu/build/carrier_qasm circuit.qasm --backend cpu --precision 17 \
    --mode iter --key 0101 --report-dir out/

# the same amplitude with the arbitrary-precision build
cpp/build/carrier_qasm circuit.qasm --precision 17 --mode iter --key 0101 --report-dir out/

# 1000 samples
cpp-gpu/build/carrier_qasm circuit.qasm --backend cpu --mode shot --shots 1000 --seed 1
```

Each run writes `README.md` and `result.csv` (plus `counts.csv` in shot mode) to the report directory. Use `--no-report` to skip these files. The paper's benchmark circuits and reference values are distributed with the paper's supplementary material.

## License

PolyForm Noncommercial License 1.0.0 (see `LICENSE`). You may use, modify and share this software for noncommercial purposes only. For commercial use, contact the author for a separate license: flyingtext@nate.com

Required Notice: Copyright 2026 Jihyeon Yoon

## Citation

If you use this software, please cite the paper above. Machine-readable metadata is in `CITATION.cff`.
