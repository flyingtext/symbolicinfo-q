#include "sudoku/search.hpp"
#ifdef CARRIER_SUDOKU_WEBGPU
#include "carrier/common/execution/compute_backend.hpp"
#endif
#include <iomanip>
#include <iostream>
using namespace carrier;
using namespace carrier::demo::sudoku;
void board(const Board &b) {
    std::cout << '[';
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (i)
            std::cout << ',';
        std::cout << b[i];
    }
    std::cout << ']';
}
int main(int argc, char **) {
    try {
#ifdef CARRIER_SUDOKU_WEBGPU
        ComputeExecutor::select(argc > 1 ? ComputeBackend::webgpu : ComputeBackend::cpu);
        if (argc > 1) {
            try {
                ComputeExecutor::initialize();
            } catch (const GpuUnavailable &e) {
                std::cerr << e.what();
                return 77;
            }
        }
#else
        (void)argc;
#endif
        std::cout << std::scientific << std::setprecision(std::numeric_limits<Real>::max_digits10)
                  << "{\"generation\":[";
        bool first = true;
        for (std::size_t n : {1, 4, 6, 9, 16, 36})
            for (std::uint64_t seed :
                 {std::uint64_t(0), std::uint64_t(42), std::numeric_limits<std::uint64_t>::max()}) {
                if (!first)
                    std::cout << ',';
                first = false;
                const auto shape = Shape::make(n);
                const auto [solution, puzzle] = generate(shape, seed, n * n / 4);
                std::cout << "{\"n\":" << n << ",\"rows\":" << shape.rows << ",\"cols\":" << shape.cols
                          << ",\"seed\":\"" << seed << "\",\"blanks\":" << n * n / 4 << ",\"solution\":";
                board(solution);
                std::cout << ",\"puzzle\":";
                board(puzzle);
                std::cout << '}';
            }
        std::cout << "],\"circuits\":[";
        auto shape = Shape::make(4);
        auto whole = Encoding::whole(shape, generate(shape, 42, 8).second);
        Encoding ternary{shape, Board(16), Board(16), {{0, {1, 2, 3}, 0, 2}, {1, {1, 2, 3}, 2, 2}}, 4};
        bool first_circuit = true;
        for (const auto &e : {whole, ternary}) {
            if (!first_circuit) std::cout << ',';
            first_circuit = false;
            const auto circuit = CostCircuit::sparse(e);
            const Angles angles{{0.06f, -0.3f}, {0.12f, -0.3f}};
            const auto state = circuit.prepare(angles);
            std::cout << "{\"n\":4,\"base\":";
            board(e.base);
            std::cout << ",\"clues\":";
            board(e.clues);
            std::cout << ",\"qubits\":" << e.qubits << ",\"choices\":[";
            bool comma = false;
            for (const auto &c : e.choices) {
                if (comma)
                    std::cout << ',';
                comma = true;
                std::cout << "{\"cell\":" << c.cell << ",\"values\":";
                board(c.values);
                std::cout << ",\"offset\":" << c.offset << ",\"bits\":" << c.bits << '}';
            }
            std::cout << "],\"terms\":[";
            comma = false;
            for (const auto &[mask, v] : circuit.terms) {
                if (comma)
                    std::cout << ',';
                comma = true;
                std::cout << "[\"" << mask << "\"," << v << ']';
            }
            std::cout << "],\"uniform\":" << circuit.uniform_energy()
                      << ",\"angles\":[[0.06,-0.3],[0.12,-0.3]],\"amplitudes\":[";
            for (std::size_t key = 0; key < (std::size_t(1) << e.qubits); ++key) {
                if (key)
                    std::cout << ',';
                auto z = state.amplitude(Integer(key)).complex();
                std::cout << '[' << z.real << ',' << z.imag << ']';
            }
            std::cout << "],\"costs\":[";
            for (std::size_t key = 0; key < (std::size_t(1) << e.qubits); ++key) {
                if (key)
                    std::cout << ',';
                std::cout << e.cost(Integer(key));
            }
            std::cout << "],\"samples\":[";
            comma = false;
            for (auto backend : {SamplingBackend::dd, SamplingBackend::walsh}) {
                if (comma)
                    std::cout << ',';
                comma = true;
                ShotSampler sampler(circuit, angles, backend, 100000);
                auto counts = sampler.sample(1024, 42);
                std::cout << '[';
                bool inner = false;
                for (const auto &[key, count] : counts) {
                    if (inner)
                        std::cout << ',';
                    inner = true;
                    std::cout << "[\"" << key << "\"," << count << ']';
                }
                std::cout << ']';
            }
            std::cout << "]}";
        }
        std::cout << "]";
#ifdef CARRIER_SUDOKU_WEBGPU
        std::cout << ",\"gpu_dispatches\":" << ComputeExecutor::statistics().dispatches;
#endif
        std::cout << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
