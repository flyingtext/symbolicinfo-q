#include "support/tsp/tsp.hpp"
#ifdef CARRIER_TSP_WEBGPU
#include "carrier/common/execution/compute_backend.hpp"
#endif
#include <string_view>
namespace {
carrier::Integer decimal(std::string_view s) {
    if (s.empty())
        throw std::invalid_argument("empty integer");
    carrier::Integer n = 0;
    for (char c : s) {
        if (c < '0' || c > '9')
            throw std::invalid_argument("expected nonnegative decimal integer");
        n = n * 10 + (c - '0');
    }
    return n;
}
void usage() {
    std::cout << "  --solver qaoa|classical|hybrid (default qaoa; independent of compute backend)\n";
    std::cout << "random_tsp [--cities 20] [--iterations 30] [--qubits 4] [--depth 1]\n"
                 "  [--rng legacy|indexed]\n"
                 "  [--pair-near-percent 75] [--shots 16] [--seed 42] [--timings] [--pair-window 0]\n"
                 "Qubits bound disjoint swap decisions; active_qubits = min(qubits, (cities-1)/2).\n"
                 "TSP heuristic: structured swap-cost QAOA; only sampled tours are evaluated.\n"
                 "--pair-window bounds pairing locality (default 0: unrestricted global random pairs). --timings prints stage times.\n"
                 "--depth counts QAOA layers; --shots is per iteration. CARRIER_THREADS sets CPU workers.\n"
#ifdef CARRIER_TSP_WEBGPU
                 "  [--backend cpu|gpu|hybrid|auto] (default cpu)\n"
#endif
        ;
}
} // namespace
int main(int argc, char **argv) {
    try {
        tsp::Options o;
#ifdef CARRIER_TSP_WEBGPU
        auto backend = carrier::ComputeBackend::cpu;
#endif
        for (int i = 1; i < argc; ++i) {
            std::string_view flag = argv[i];
            if (flag == "--help" || flag == "-h") {
                usage();
                return 0;
            }
            if (flag == "--timings") { o.timings=true;continue; }
            if (flag == "--candidates")
                throw std::invalid_argument("--candidates was replaced by --qubits Q (swap decision budget)");
            if (++i == argc)
                throw std::invalid_argument("missing value for " + std::string(flag));
#ifdef CARRIER_TSP_WEBGPU
            if (flag == "--backend") {
                backend = carrier::parse_compute_backend(argv[i]);
                continue;
            }
#endif
            if (flag == "--solver") {
                o.solver = optimization::parse_solver(argv[i]);
                continue;
            }
            if(flag=="--rng") {
                const std::string_view mode=argv[i];
                if(mode=="legacy")o.indexed_rng=false;
                else if(mode=="indexed")o.indexed_rng=true;
                else throw std::invalid_argument("--rng must be legacy or indexed");
                continue;
            }
            const auto n = decimal(argv[i]);
            if (flag == "--cities")
                o.cities = carrier::detail::index(n);
            else if (flag == "--iterations")
                o.iterations = carrier::detail::index(n);
            else if (flag == "--qubits")
                o.qubits = carrier::detail::index(n);
            else if (flag == "--pair-window")
                o.pair_window = carrier::detail::index(n);
            else if (flag == "--pair-near-percent")
                o.pair_near_percent = carrier::detail::index(n);
            else if (flag == "--depth")
                o.depth = carrier::detail::index(n);
            else if (flag == "--shots")
                o.shots = n;
            else if (flag == "--seed")
                o.seed = n;
            else
                throw std::invalid_argument("unknown flag: " + std::string(flag));
        }
        if (!o.cities)
            throw std::invalid_argument("cities must be positive");
        const auto active_qubits = o.active_qubits();
        if (o.solver != optimization::SolverMode::classical && o.pair_near_percent>100)
            throw std::invalid_argument("pair-near-percent must be in 0..100");
        if (o.solver != optimization::SolverMode::classical && (o.shots == 0 || o.depth == 0))
            throw std::invalid_argument("shots and depth must be positive");
#ifdef CARRIER_TSP_WEBGPU
        carrier::ComputeExecutor::select(backend);
        if (o.solver != optimization::SolverMode::classical && carrier::is_gpu_backend(backend))
            std::cout << "adapter=" << carrier::ComputeExecutor::initialize() << std::endl;
#endif
        boost::random::mt19937 random;
        std::vector<unsigned> words;
        auto seed = o.seed;
        do {
            words.push_back((seed & carrier::Integer("4294967295")).convert_to<unsigned>());
            seed >>= 32;
        } while (seed != 0);
        boost::random::seed_seq sequence(words.begin(), words.end());
        random.seed(sequence);
        const auto started = std::chrono::steady_clock::now();
        tsp::Problem problem(o, random);
        std::cout << "ensemble=carrier-tsp-swap-v4 cities=" << o.cities << " seed=" << o.seed << std::endl;
        for (std::size_t i = 0; i < problem.cities.size(); ++i) {
            const auto &c = problem.cities[i];
            std::cout << "city=" << i << " x=" << c.x << " y=" << c.y << '\n';
        }
        std::cout << "solver=" << optimization::solver_name(o.solver);
        if (o.solver != optimization::SolverMode::classical)
            std::cout << " qubits=" << o.qubits << " active_qubits=" << active_qubits << " pair_window=" << o.pair_window << " pair_near_percent=" << o.pair_near_percent;
        std::cout << std::endl;
        tsp::Solver(problem, random).run();
        std::cout << "elapsed_s="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << std::endl;
    } catch (const std::exception &e) {
        std::cerr << "random_tsp: " << e.what() << '\n';
        return 1;
    }
}
