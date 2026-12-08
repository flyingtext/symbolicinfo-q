#include "support/vrp/vrp.hpp"
#ifdef CARRIER_VRP_WEBGPU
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
    std::cout << "random_vrp [--customers 20] [--vehicles 4] [--capacity 0] [--demand-max 5]\n"
                 "  [--rng legacy|indexed]\n"
                 "  [--iterations 30] [--qubits 4] [--depth 1] [--pair-near-percent 75] [--shots 16] [--seed 42]\n"
                 "Qubits bound capacity-preserving swap decisions. Capacity 0 fits seed routes.\n"
                 "CVRP heuristic: structured swap-cost QAOA; only sampled routes are evaluated.\n"
                 "--depth counts QAOA layers; --shots is per iteration. CARRIER_THREADS sets CPU workers.\n"
#ifdef CARRIER_VRP_WEBGPU
                 "  [--backend cpu|gpu|hybrid|auto] (default cpu)\n"
#endif
        ;
}
} // namespace
int main(int argc, char **argv) {
    try {
        vrp::Options o;
#ifdef CARRIER_VRP_WEBGPU
        auto backend = carrier::ComputeBackend::cpu;
#endif
        for (int i = 1; i < argc; ++i) {
            std::string_view flag = argv[i];
            if (flag == "--help" || flag == "-h") {
                usage();
                return 0;
            }
            if (flag == "--candidates")
                throw std::invalid_argument("--candidates was replaced by --qubits Q (swap decision budget)");
            if (++i == argc)
                throw std::invalid_argument("missing value for " + std::string(flag));
#ifdef CARRIER_VRP_WEBGPU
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
            if (flag == "--customers")
                o.customers = carrier::detail::index(n);
            else if (flag == "--vehicles")
                o.vehicles = carrier::detail::index(n);
            else if (flag == "--capacity")
                o.capacity = n;
            else if (flag == "--demand-max")
                o.demand_max = n;
            else if (flag == "--iterations")
                o.iterations = carrier::detail::index(n);
            else if (flag == "--qubits")
                o.qubits = carrier::detail::index(n);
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
        if (!o.customers || !o.vehicles || o.vehicles > o.customers)
            throw std::invalid_argument("require customers >= vehicles > 0");
        if (o.demand_max < 1 || o.demand_max > carrier::Integer("4294967296"))
            throw std::invalid_argument("demand-max must be in 1..4294967296");
        if (o.solver != optimization::SolverMode::classical && o.qubits==0)
            throw std::invalid_argument("qubits must be positive");
        if (o.solver != optimization::SolverMode::classical && o.pair_near_percent>100)
            throw std::invalid_argument("pair-near-percent must be in 0..100");
        if (o.solver != optimization::SolverMode::classical && (o.shots == 0 || o.depth == 0))
            throw std::invalid_argument("shots and depth must be positive");
#ifdef CARRIER_VRP_WEBGPU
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
        vrp::Problem problem(o, random);
        std::cout << "ensemble=carrier-cvrp-swap-v3 customers=" << o.customers << " vehicles=" << o.vehicles
                  << " capacity=" << problem.capacity << " seed=" << o.seed << std::endl;
        for (std::size_t i = 0; i < problem.customers.size(); ++i) {
            const auto &c = problem.customers[i];
            std::cout << "customer=" << i << " x=" << c.x << " y=" << c.y << " demand=" << c.demand << '\n';
        }
        std::cout << "solver=" << optimization::solver_name(o.solver);
        if(o.solver != optimization::SolverMode::classical)std::cout << " qubits=" << o.qubits << " pair_near_percent=" << o.pair_near_percent;
        std::cout << std::endl;
        vrp::Solver(problem, random).run();
        std::cout << "elapsed_s="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << std::endl;
    } catch (const std::exception &e) {
        std::cerr << "random_vrp: " << e.what() << '\n';
        return 1;
    }
}
