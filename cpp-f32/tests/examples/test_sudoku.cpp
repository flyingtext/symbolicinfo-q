#include "sudoku/search.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
using namespace carrier::demo::sudoku;
void check(bool value, const std::source_location at = std::source_location::current()) {
    if (!value)
        throw std::runtime_error("Sudoku check failed at line " + std::to_string(at.line()));
}
template <class E = std::exception, class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const E &) {
        rejected = true;
    }
    check(rejected);
}
void near(Real a, Real b, Real tolerance = 2e-5f) { check(std::abs(a - b) <= tolerance * (1 + std::abs(b))); }
int main() {
    try {
        // Noncontiguous labels, complex amplitudes, skipped variables and both
        // conditioning orders: compare direct DD Born weights with enumeration.
        Factor factor;
        factor.variables = {2, 7, 20};
        for (unsigned key = 0; key < 8; ++key)
            factor.entries.emplace(Integer(key), Number(Complex{Real(key % 3), Real(key % 2)}));
        const auto dag = DecisionSamplingDag::compile(DecisionDiagram::from_sparse(factor));
        for (unsigned mask = 0; mask < 8; ++mask)
            for (unsigned pattern = 0; pattern < 8; ++pattern) {
                if ((pattern & mask) != pattern)
                    continue;
                for (unsigned bit = 0; bit < 3; ++bit) {
                    if (mask & (1u << bit))
                        continue;
                    double mass[2]{};
                    for (unsigned key = 0; key < 8; ++key)
                        if ((key & mask) == pattern) {
                            const auto z = factor.entries.at(Integer(key)).complex();
                            mass[(key >> bit) & 1] += double(z.real) * z.real + double(z.imag) * z.imag;
                        }
                    if (mass[0] + mass[1] > 0)
                        near(dag->probability_zero(bit, Integer(mask), Integer(pattern)),
                             Real(mass[0] / (mass[0] + mass[1])));
                    else
                        rejects([&] { dag->probability_zero(bit, Integer(mask), Integer(pattern)); });
                }
            }
        rejects([&] { dag->probability_zero(0, Integer(1), Integer(0)); });
        check(dag->ordered());
        const auto bounded = DecisionSamplingDag::compile(DecisionDiagram::from_sparse(factor), 0);
        check(!bounded->ordered());
        for (unsigned key = 1; key < 8; ++key) {
            auto node = dag->root();
            Integer prefix = 0, mask = 0;
            for (std::size_t bit = 3; bit-- > 0;) {
                auto step = dag->step(bit, node);
                near(step.probability, bounded->probability_zero(bit, mask, prefix));
                bool high = (key >> bit) & 1;
                if ((high && step.probability == 1) || (!high && step.probability == 0))
                    break;
                node = high ? step.high : step.low;
                boost::multiprecision::bit_set(mask, bit);
                if (high)
                    boost::multiprecision::bit_set(prefix, bit);
            }
        }

        Factor narrow;
        for (unsigned q = 0; q < 256; ++q)
            narrow.variables.emplace_back(q);
        narrow.entries.emplace(Integer(0), Number(Integer(1) << 512));
        const auto narrow_dag = DecisionSamplingDag::compile(DecisionDiagram::from_sparse(narrow));
        near(narrow_dag->probability_zero(255, Integer(0), Integer(0)), 1);
        near(narrow_dag->probability_zero(0, Integer(0), Integer(0)), 1);
        for (std::size_t n : {1, 4, 6, 9, 16, 36, 256}) {
            const auto s = Shape::make(n);
            for (std::size_t blanks : {std::size_t(0), n * n / 3, n * n}) {
                auto [solution, puzzle] = generate(s, 42, blanks);
                check(s.valid(solution, puzzle));
                check(std::size_t(std::count(puzzle.begin(), puzzle.end(), 0)) == blanks);
                check(generate(s, 42, blanks) == std::pair(solution, puzzle));
            }
        }
        rejects([] { Shape::make(0); });
        rejects([] { Shape::make(257); });
        rejects([] { Shape::make(4, unlimited, 2); });
        rejects([] { Shape::make(9, 2, 3); });
        const auto s = Shape::make(4);
        check(Shape::make(6).cols == 3);
        check(Shape::make(6, {}, 2).rows == 3);
        check(parse_puzzle("1,2,3,4,3,4,1,2,2,1,4,3,4,3,2,1", s).size() == 16);
        rejects([&] { parse_puzzle("123", s); });
        rejects([&] { Encoding::whole(s, parse_puzzle("1100000000000000", s)); });
        rejects([&] { Encoding::whole(s, Board(16), 12); });
        check(Encoding::whole(s, Board(16)).qubits == 32);
        std::vector<Board> ds{{1, 2}, {1, 2}, {1, 2, 3}, {3, 4}};
        check(filter_unit({0, 1, 2, 3}, ds, 4).value());
        check(ds[2] == Board{3});
        check(ds[3] == Board{4});
        ds = {{1, 2}, {1, 2}, {1, 2}, {3, 4}};
        check(!filter_unit({0, 1, 2, 3}, ds, 4));
        auto p = generate(Shape::make(9), 42, 20).second;
        check(propagate(Shape::make(9), p));
        check(Shape::make(9).valid(p, generate(Shape::make(9), 42, 20).second));
        auto wide = Encoding::local(Shape::make(25), Board(625), unlimited, 128, 0.0);
        check(wide.qubits >= 100 && wide.qubits <= 128);
        check(uniform_conflict_bound(wide) == 0);
        auto block = Encoding::local(s, Board(16), 2, 4, {});
        check(block.choices.size() == 2 && block.qubits == 4);
        check(uniform_conflict_bound(block) > 0);
        const auto whole = Encoding::whole(s, generate(s, 42, 8).second);
        const auto circuit = CostCircuit::sparse(whole);
        for (std::size_t key = 0; key < (std::size_t(1) << whole.qubits); ++key) {
            Real value = 0;
            for (const auto &[mask, c] : circuit.terms) {
                Integer bits = mask & key;
                bool odd = false;
                while (bits != 0) {
                    odd = !odd;
                    bits &= bits - 1;
                }
                value += odd ? -c : c;
            }
            near(value, whole.cost(Integer(key)));
        }
        Encoding ternary{s, Board(16), Board(16), {{0, {1, 2, 3}, 0, 2}, {1, {1, 2, 3}, 2, 2}}, 4};
        check(!ternary.decode(3));
        check(!ternary.valid_codes(Integer(1) << 100));
        check(candidate_grid(ternary, 3).find('?') != std::string::npos);
        auto sparse = CostCircuit::sparse(ternary);
        const Angles angles{{0.06f, -0.3f}, {0.12f, -0.3f}};
        auto prepared = sparse.prepare(angles);
        Real norm = 0, invalid = 0;
        for (unsigned key = 0; key < 16; ++key) {
            const auto z = prepared.amplitude(key).complex();
            const auto p = z.real * z.real + z.imag * z.imag;
            norm += p;
            if (!ternary.valid_codes(Integer(key)))
                invalid += p;
        }
        near(norm, 1);
        check(invalid < 1e-10f);
        for (auto backend : {SamplingBackend::dd, SamplingBackend::walsh}) {
            ShotSampler sampler(sparse, angles, backend, 100000);
            auto a = sampler.sample(257, 42);
            check(a == sampler.sample(257, 42));
            std::size_t count = 0;
            for (auto [key, n] : a) {
                check(ternary.valid_codes(key));
                count += n;
            }
            check(count == 257);
            // A large request crosses the parallel-wave boundary. Indexed RNG
            // must give the same histogram as independently seeded small chunks.
            const std::size_t total = backend == SamplingBackend::walsh ? 262145 : 8193;
            const auto batch = sampler.sample(total, UINT64_MAX - 123);
            std::map<Integer, std::size_t> chunks;
            for (std::size_t offset = 0; offset < total; offset += 257) {
                const auto seed =
                    (UINT64_MAX - 123) + std::uint64_t(offset) * sparse.n * 0x9e3779b97f4a7c15ULL;
                for (const auto &[key, n] : sampler.sample(std::min<std::size_t>(257, total - offset), seed))
                    chunks[key] += n;
            }
            check(batch == chunks);
        }
        rejects<ResourceLimit>([&] { ShotSampler sampler(sparse, angles, SamplingBackend::dd, 1); });
        // Arbitrary-width keys and relative state normalization (no dense register).
        CostCircuit large;
        large.n = 140;
        for (std::size_t q = 0; q < 140; q += 2)
            large.domains.emplace_back(q, 2, 3);
        ShotSampler large_sampler(large, {{0, 0}}, SamplingBackend::dd, 100000);
        auto large_shots = large_sampler.sample(8, 42);
        bool high = false;
        for (auto [key, count] : large_shots) {
            (void)count;
            high |= (key >> 64) != 0;
            for (std::size_t q = 0; q < 140; q += 2)
                check(((key >> q) & 3) != 3);
        }
        check(high);
        auto wide_batch = large_sampler.sample(2049, 73);
        std::map<Integer, std::size_t> wide_chunks;
        for (std::size_t offset = 0; offset < 2049; offset += 127)
            for (const auto &[key, count] :
                 large_sampler.sample(std::min<std::size_t>(127, 2049 - offset),
                                      73 + std::uint64_t(offset) * 140 * 0x9e3779b97f4a7c15ULL))
                wide_chunks[key] += count;
        check(wide_batch == wide_chunks);

        for(bool reuse:{true,false,true}) {
            auto policy=optimization::Policy{}.with("0137",reuse);
            unsigned proposals=0;
            auto result=block_search(s, Board(16), 2, 4, {}, 1, {},
                [&](const Encoding& encoding,auto,auto&) {
                    check(encoding.optimizations.enabled("0137")==reuse);
                    ++proposals;return std::vector<Integer>{0,0};
                },{},policy);
            check(proposals>0 && result.outcome==Outcome::candidates_exhausted);
            check(result.stats.nodes==2 && result.stats.backtracks>0);
        }
        std::size_t calls = 0;
        auto failed = block_search(s, Board(16), 2, 4, {}, 1, {}, [&](const auto &, auto, auto &) {
            ++calls;
            return std::vector<Integer>{0, 0};
        });
        check(failed.outcome == Outcome::candidates_exhausted);
        check(failed.stats.nodes == 2);
        check(failed.stats.backtracks > 0);
        auto empty = block_search(s, Board(16), 2, 4, {}, 1, {},
                                  [](const auto &, auto, auto &) { return std::vector<Integer>{}; });
        check(empty.outcome == Outcome::candidates_exhausted && empty.stats.nodes == 1);
        auto budget = block_search(s, Board(16), 2, 4, Integer(0), 1, {},
                                   [](const auto &, auto, auto &) -> std::vector<Integer> {
                                       throw std::logic_error("budget checked before proposal");
                                   });
        check(budget.outcome == Outcome::budget_exceeded);
        auto limited = block_search(s, Board(16), 4, 8, {}, 1, {},
                                    [](const Encoding &e, auto, auto &) -> std::vector<Integer> {
                                        if (e.choices.size() > 1)
                                            throw ResourceLimit("fixture work limit");
                                        return {};
                                    });
        check(limited.stats.reductions == 2);
        ProposalConfig config;
        config.shots = 64;
        config.shot_batch = 16;
        config.sweeps = 0;
        Session session;
        std::uint64_t seed = 42;
        std::size_t evaluations = 0;
        auto first = iterate_proposal(whole, session, 1, config, seed, evaluations);
        auto second = iterate_proposal(whole, session, 2, config, seed, evaluations);
        (void)first;
        (void)second;
        check(session->preparations == 1);
        check(session->sampled->completed == 32);
        check(evaluations == 2 && seed == 44);
        SampledSetting setting;
        setting.assessment_end = 10000000;
        setting.completed = 1023;
        setting.conflict_shots = 1023;
        check(!setting.assessment_ready(10000000));
        setting.completed = 1024;
        setting.conflict_shots = 1024;
        check(setting.assessment_ready(10000000));
        setting.viable_shots = 1;
        check(!setting.assessment_ready(10000000));
        BlockRecovery recovery;
        std::size_t cells = 1;
        recovery.restart();
        for (int i = 0; i < 15; ++i)
            check(!recovery.advance(cells, 16));
        check(recovery.advance(cells, 16) && cells == 2);
        recovery.restart();
        check(recovery.required_advances == 32);
        recovery.interrupted();
        check(recovery.advances == 0);
        IncrementalAngles search{{{0.06f, -0.3f}}, true, {}, 0};
        check(search.advance({{0, 0}}, 10, 1) == Angles{{{0.06f, -0.3f}}});
        auto probe = search.advance({{0.06f, -0.3f}}, 5, 1);
        near(probe[0][0], -0.02f);
        auto optimized = optimize_pass({{0.06f, -0.3f}}, 1, true, false,
                                       [&](const auto &a) { return evaluate_stream(whole, circuit, a); });
        check(optimized.evaluations == 6);
        check(optimized.stats.energy < circuit.uniform_energy());
        std::cout << "Sudoku model, constraints, QAOA domains, DD/Walsh, wide keys, sampling reuse, budgets "
                     "and search regressions passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
