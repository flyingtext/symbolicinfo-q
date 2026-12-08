#include "carrier/common/execution/parallel.hpp"
#include "support/sudoku/search.hpp"
#ifdef CARRIER_SUDOKU_WEBGPU
#include "carrier/common/execution/compute_backend.hpp"
#endif
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
namespace {
using namespace carrier;
using namespace carrier::demo::sudoku;
void help() {
    std::cout
        << R"(sudoku_demo [--size N] [--seed U64] [--blanks COUNT] [--interactive | --no-interactive] [--no-live] [--refresh-ms MS] [--verbose] [--delay-ms MS] [--shots N] [--shot-batch N] [--dd-work-nodes N] [--block-cells N] [--block-conflict-budget 0..1|unlimited] [--block-qubits N] [--max-search-nodes N] [--proposal-rounds N] [--sampling-backend auto|dd|walsh] [--sampling-seed U64] [--box-rows R] [--box-cols C] [--puzzle GRID] [--max-qubits N] [--layers 1..4] [--sweeps 0..10] [--threads N]
Grid: compact 0/. blanks, 1..9/A..Z values; or size*size comma/space-separated integers. Size: 1..256. Default boxes use the nearest divisor below sqrt(size).
TTY input/output enables the keyboard dashboard by default (--no-interactive disables it): 1-5/Tab candidates, Space freeze display, r latest, arrows pan, +/- refresh, h help, q close dashboard. Calculation continues while the display is frozen. --no-live and --verbose select plain output.
Live output refreshes at most once per 1000ms; --refresh-ms changes this without slowing computation. --no-live prints only initial/final results; --verbose enables detailed iteration logs.
Defaults: block-conflict-budget=0 selects cells with zero pair collision risk and skips incompatible cells to keep growing the block. Set --block-conflict-budget unlimited to disable this policy. Whole-puzzle mode (--block-cells 0) keeps the full circuit. Bad angle assessments with >=50% conflicts and no viable draws advance after 1024 shots even when --shots is larger. Other assessments retain the requested shot budget.
Defaults: shots=256 per angle assessment, shot-batch=1024 per iteration, layers=1, sweeps=1, block-qubits=0 (unlimited), dd-work-nodes=100000, proposal-rounds=0 (continue until a viable proposal), unlimited block cells and search nodes. --proposal-rounds N limits iterations per block or whole-puzzle circuit; 0 is unlimited. --max-search-nodes N optionally sets an arbitrary-size integer budget; unlimited removes it. --block-cells N accepts an arbitrary-size nonnegative integer, capped to the grid size (0 selects whole-puzzle mode). Use --shots 0 for exact enumeration or --block-qubits 0 to disable the explicit qubit cap. A positive --dd-work-nodes budget enables resource-based block resizing; 0 explicitly disables that budget.
Local constraints build QAOA gates; costs and probabilities are iterated. No general solution guarantee.
)";
#ifdef CARRIER_SUDOKU_WEBGPU
    std::cout << "  --backend cpu|webgpu|auto: C++ compute backend (default cpu); independent of "
                 "--sampling-backend.\n";
#endif
}
std::uint64_t u64(const std::string &value) {
    auto n = decimal(value);
    if (n > std::numeric_limits<std::uint64_t>::max())
        throw std::invalid_argument("seed outside uint64 range");
    return n.convert_to<std::uint64_t>();
}
std::string angles_text(const Angles &angles) {
    std::ostringstream s;
    s << '[';
    for (std::size_t i = 0; i < angles.size(); ++i) {
        if (i)
            s << ", ";
        s << '[' << angles[i][0] << ", " << angles[i][1] << ']';
    }
    s << ']';
    return s.str();
}
} // namespace
int main(int argc, char **argv) {
    try {
        std::size_t n = 9, budget = unlimited, block_qubits = 0, rounds = 0;
        std::optional<std::size_t> rows, cols, blanks;
        std::optional<std::uint64_t> seed;
        std::optional<std::string> puzzle;
        std::optional<Integer> requested_cells, max_search_nodes;
        std::uint64_t sampling_seed = 42, refresh = 1000;
        std::optional<double> conflict_budget = 0;
        bool live = Display::output_terminal(), interactive = Display::input_terminal() && live;
        ProposalConfig config;
#ifdef CARRIER_SUDOKU_WEBGPU
        ComputeBackend compute = ComputeBackend::cpu;
#endif
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                help();
                return 0;
            }
            if (arg == "--interactive") {
                interactive = true;
                continue;
            }
            if (arg == "--no-interactive") {
                interactive = false;
                continue;
            }
            if (arg == "--no-live") {
                live = false;
                continue;
            }
            if (arg == "--verbose") {
                config.verbose = true;
                continue;
            }
            if (++i == argc)
                throw std::invalid_argument("missing option value for " + arg);
            const std::string value = argv[i];
            if (arg == "--size")
                n = host_count(value);
            else if (arg == "--box-rows")
                rows = host_count(value);
            else if (arg == "--box-cols")
                cols = host_count(value);
            else if (arg == "--puzzle")
                puzzle = value;
            else if (arg == "--seed")
                seed = u64(value);
            else if (arg == "--blanks")
                blanks = host_count(value);
            else if (arg == "--max-qubits")
                budget = host_count(value);
            else if (arg == "--layers")
                config.layers = host_count(value);
            else if (arg == "--sweeps")
                config.sweeps = host_count(value);
            else if (arg == "--shots")
                config.shots = host_count(value);
            else if (arg == "--shot-batch")
                config.shot_batch = host_count(value);
            else if (arg == "--dd-work-nodes")
                config.max_nodes = host_count(value);
            else if (arg == "--block-qubits")
                block_qubits = host_count(value);
            else if (arg == "--block-cells")
                requested_cells = decimal(value);
            else if (arg == "--proposal-rounds")
                rounds = host_count(value);
            else if (arg == "--max-search-nodes") {
                if (value == "unlimited")
                    max_search_nodes.reset();
                else
                    max_search_nodes = decimal(value);
            } else if (arg == "--block-conflict-budget") {
                if (value == "unlimited")
                    conflict_budget.reset();
                else {
                    std::size_t used = 0;
                    const auto risk = std::stod(value, &used);
                    if (used != value.size() || !std::isfinite(risk) || risk < 0 || risk > 1)
                        throw std::invalid_argument("--block-conflict-budget must be 0..=1 or unlimited");
                    conflict_budget = risk;
                }
            } else if (arg == "--sampling-seed")
                sampling_seed = u64(value);
            else if (arg == "--sampling-backend") {
                if (value == "auto")
                    config.backend = SamplingBackend::automatic;
                else if (value == "dd")
                    config.backend = SamplingBackend::dd;
                else if (value == "walsh")
                    config.backend = SamplingBackend::walsh;
                else
                    throw std::invalid_argument("unknown sampling backend");
            } else if (arg == "--delay-ms")
                config.delay_ms = u64(value);
            else if (arg == "--refresh-ms") {
                refresh = u64(value);
                if (!refresh)
                    throw std::invalid_argument("--refresh-ms must be positive");
            } else if (arg == "--threads") {
                if (!host_count(value))
                    throw std::invalid_argument("--threads must be positive");
#ifdef _WIN32
                if (_putenv_s("CARRIER_THREADS", value.c_str()))
                    throw std::runtime_error("cannot set worker count");
#else
                if (setenv("CARRIER_THREADS", value.c_str(), 1))
                    throw std::runtime_error("cannot set worker count");
#endif
            }
#ifdef CARRIER_SUDOKU_WEBGPU
            else if (arg == "--backend") {
                if (value == "cpu")
                    compute = ComputeBackend::cpu;
                else if (value == "webgpu")
                    compute = ComputeBackend::webgpu;
                else if (value == "auto")
                    compute = ComputeBackend::automatic;
                else
                    throw std::invalid_argument("backend must be cpu, webgpu or auto");
            }
#endif
            else
                throw std::invalid_argument("unknown option " + arg);
        }
        if (!config.shot_batch)
            throw std::invalid_argument("--shot-batch must be positive");
        if (config.delay_ms > 5000)
            throw std::invalid_argument("--delay-ms must be 0..=5000");
        if (config.layers < 1 || config.layers > 4 || config.sweeps > 10)
            throw std::invalid_argument("invalid QAOA limits; see --help");
        if (refresh > std::uint64_t(std::numeric_limits<std::int64_t>::max() / 1000000))
            throw std::invalid_argument("--refresh-ms exceeds supported clock interval");
        const auto shape = Shape::make(n, rows, cols);
        config.live = live;
        const std::size_t cells = requested_cells
                                      ? std::min(*requested_cells, Integer(n * n)).convert_to<std::size_t>()
                                      : unlimited;
        if (puzzle && blanks)
            throw std::invalid_argument("--blanks cannot be combined with --puzzle");
#ifdef CARRIER_SUDOKU_WEBGPU
        ComputeExecutor::select(compute);
        if (compute == ComputeBackend::webgpu)
            std::cerr << "adapter=" << ComputeExecutor::initialize() << '\n';
#endif
        Board clues;
        std::optional<Board> original;
        if (puzzle)
            clues = parse_puzzle(*puzzle, shape);
        else {
            const auto selected =
                seed.value_or(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::system_clock::now().time_since_epoch())
                                                .count()));
            const auto count = blanks.value_or(n * n / 4);
            auto generated = generate(shape, selected, count);
            original = std::move(generated.first);
            clues = std::move(generated.second);
            std::cout << "puzzle_seed=" << selected << "\nGenerated complete solution, then removed exactly "
                      << count << " cells\n";
        }
        if (live)
            std::cout << "\033[2J\033[H";
        std::cout << std::boolalpha << board_text(clues, n) << "Sudoku: " << n << 'x' << n
                  << ", boxes=" << shape.rows << 'x' << shape.cols << '\n'
                  << std::flush;
        const auto start = std::chrono::steady_clock::now();
        std::size_t evaluations = 0;
        if (cells > 0) {
            std::cout << "mode=block QAOA shots=" << config.shots << " layers=" << config.layers
                      << " sweeps=" << config.sweeps
                      << " cell_limit=" << (cells == unlimited ? "unlimited" : std::to_string(cells))
                      << " adaptive_block_qubits=" << block_qubits
                      << " (0 disables qubit cap) dd_work_nodes=" << config.max_nodes
                      << "\nblock_conflict_budget="
                      << (conflict_budget ? std::to_string(*conflict_budget) : "unlimited") << std::endl;
            Display display(shape, clues, live, interactive, config.verbose, refresh);
            auto result = block_search(
                shape, clues, cells, block_qubits ? std::min(budget, block_qubits) : budget, max_search_nodes,
                rounds, conflict_budget,
                [&](const auto &e, auto round, auto &session) {
                    auto stats =
                        iterate_proposal(e, session, round + 1, config, sampling_seed, evaluations, &display);
                    std::vector<Integer> keys;
                    for (const auto &p : stats.candidates)
                        keys.push_back(p.first);
                    return keys;
                },
                [&](const auto &event, const auto &board, auto depth, const auto &stats) {
                    if (config.verbose)
                        std::cout << "Search event=" << event
                                  << " remaining=" << std::count(board.begin(), board.end(), 0)
                                  << " depth=" << depth << " nodes=" << stats.nodes
                                  << " backtracks=" << stats.backtracks << std::endl;
                    display.search(event, board, depth, stats);
                });
            display.finish();
            if (!evaluations)
                std::cout << "No quantum circuit executed (classical propagation or search budget)\n";
            const auto &s = result.stats;
            std::cout << "search_nodes=" << s.nodes << " backtracks=" << s.backtracks
                      << " qaoa_blocks=" << s.blocks << " qaoa_retries=" << s.retries
                      << " block_reductions=" << s.reductions
                      << " stagnation_reductions=" << s.stagnation_reductions
                      << " fine_restarts=" << s.fine_restarts << " block_growths=" << s.block_growths
                      << " evaluation_batches=" << evaluations << '\n';
            if (result.outcome == Outcome::budget_exceeded)
                throw std::runtime_error("Search node budget exhausted; solution existence is unknown. Raise "
                                         "or omit --max-search-nodes.");
            if (result.outcome == Outcome::candidates_exhausted)
                throw std::runtime_error(
                    "QAOA iteration limit exhausted; no solution found (not proof of unsatisfiability). Use "
                    "--proposal-rounds 0 to keep iterating, or raise the explicit limit.");
            std::cout << board_text(result.board, n) << "valid=" << shape.valid(result.board, clues) << '\n';
            if (original)
                std::cout << "matches_generated_solution=" << (result.board == *original) << '\n';
            return 0;
        }
        const auto e = Encoding::whole(shape, clues, budget);
        std::cout << "choice_cells=" << e.choices.size() << " qubits=" << e.qubits
                  << "; candidates from givens only\n";
        if (!e.qubits) {
            std::cout << board_text(e.base, n) << "valid=" << shape.valid(e.base, e.clues)
                      << "; classical preprocessing only, no quantum circuit executed\n";
            if (original)
                std::cout << "matches_generated_solution=" << (e.base == *original) << '\n';
            return 0;
        }
        Display display(shape, clues, live, interactive, config.verbose, refresh);
        display.preparing(e);
        ProposalSession prepared;
        prepared.circuit = CostCircuit::sparse(
            e, [&](const auto &label, auto done, auto total) { display.phase(label, done, total); });
        const auto uniform = prepared.circuit.uniform_energy();
        if (!display.active())
            std::cout << prepared.circuit.terms.size() << " sparse Pauli terms; " << (Integer(1) << e.qubits)
                      << " possible basis states; no dense tables\nevaluation_mode="
                      << (config.shots ? "shot estimates (no basis enumeration)" : "exact enumeration")
                      << " shots=" << config.shots << " backend="
                      << (config.backend == SamplingBackend::walsh ? "Walsh"
                          : config.backend == SamplingBackend::dd  ? "Dd"
                                                                   : "Auto")
                      << std::endl;
        for (std::size_t i = 0; i < config.layers; ++i)
            prepared.angles.push_back({0.06f * Real(i + 1), -0.3f});
        Session session(std::move(prepared));
        StreamStats result;
        for (std::size_t iteration = 1;; ++iteration) {
            result = iterate_proposal(e, session, iteration, config, sampling_seed, evaluations, &display);
            if (!result.candidates.empty() || (rounds && iteration >= rounds))
                break;
        }
        display.finish();
        std::cout << std::fixed << std::setprecision(9) << "expected_cost: uniform=" << uniform
                  << " optimized=" << result.energy << "; valid_probability=" << result.success
                  << "; evaluations=" << evaluations << " elapsed="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << "s\ninvalid_code_probability=" << result.invalid
                  << "\nangles=" << angles_text(session->angles) << '\n';
        for (const auto &[key, p] : result.top)
            std::cout << "candidate=" << key << " probability=" << p << " cost=" << e.cost(key) << '\n';
        if (result.top.empty() && result.candidates.empty())
            throw std::runtime_error("no observed candidate");
        const auto &candidate = result.candidates.empty() ? result.top.front() : result.candidates.front();
        std::cout << (result.candidates.empty()
                          ? "Iteration limit reached; most frequent candidate is not accepted:\n"
                          : "Viable observed candidate, checked against Sudoku constraints:\n");
        if (auto board = e.decode(candidate.first)) {
            std::cout << board_text(*board, n) << "valid=" << shape.valid(*board, e.clues) << '\n';
            if (original)
                std::cout << "matches_generated_solution=" << (*board == *original) << '\n';
        } else
            std::cout << "invalid binary candidate code\n";
        if (result.candidates.empty())
            throw std::runtime_error("Iteration limit reached without a viable bitstring; solution existence "
                                     "is unknown. Increase --proposal-rounds or use 0 to continue.");
        return 0;
    } catch (const Interrupted &error) {
        std::cerr << "sudoku_demo: " << error.what() << '\n';
        return 130;
    } catch (const std::exception &error) {
        std::cerr << "sudoku_demo: " << error.what() << '\n';
        return 1;
    }
}
