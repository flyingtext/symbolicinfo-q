#pragma once
#include "display.hpp"
#include "quantum.hpp"
namespace carrier::demo::sudoku {
struct ProposalConfig {
    std::size_t layers = 1, sweeps = 1, shots = 256, shot_batch = 1024, max_nodes = 100000;
    SamplingBackend backend = SamplingBackend::automatic;
    bool live = false, verbose = false;
    std::uint64_t delay_ms = 0;
};
struct Observation {
    std::size_t count = 0;
    Real cost = 0;
    bool viable = false, invalid = false;
};
struct SampledSetting {
    std::unique_ptr<ShotSampler> sampler;
    std::map<Integer, Observation> observations;
    std::vector<std::pair<Integer, std::size_t>> top;
    std::size_t completed = 0, assessment_end = 0, viable_shots = 0, invalid_shots = 0, conflict_shots = 0,
                propagation_shots = 0;
    Real weighted_cost = 0;
    StreamStats merge(const Encoding &, const std::map<Integer, std::size_t> &, const std::set<Integer> &,
                      Display *);
    bool assessment_ready(std::size_t requested) const;
    bool all_codes_observed(const Encoding &) const;
};
struct IncrementalAngles {
    Angles initial;
    bool initial_pending = false;
    std::optional<std::pair<Angles, Real>> best;
    std::size_t probe = 0;
    Angles advance(const Angles &, Real energy, std::size_t sweeps);
};
struct ProposalSession {
    CostCircuit circuit;
    Angles angles;
    std::optional<StreamStats> previous;
    std::set<Integer> excluded;
    std::size_t preparations = 0, no_progress_shots = 0;
    std::optional<SampledSetting> sampled;
    std::optional<IncrementalAngles> search;
};
using Session = std::optional<ProposalSession>;
StreamStats evaluate_stream(const Encoding &, const CostCircuit &, const Angles &,
                            Display *display = nullptr);
StreamStats iterate_proposal(const Encoding &, Session &, std::size_t iteration, const ProposalConfig &,
                             std::uint64_t &seed, std::size_t &evaluations, Display *display = nullptr);
struct Optimized {
    Angles angles;
    StreamStats stats;
    std::size_t evaluations;
};
Optimized optimize_pass(Angles, std::size_t sweeps, bool initialize, bool stop_on_candidate,
                        const std::function<StreamStats(const Angles &)> &evaluate,
                        const std::function<void(std::size_t, const StreamStats &)> &observe = {});
struct BlockRecovery {
    bool active = false;
    std::size_t advances = 0, required_advances = 0;
    void restart();
    void interrupted() { advances = 0; }
    bool advance(std::size_t &cells, std::size_t requested);
};
enum class Outcome { solved, candidates_exhausted, budget_exceeded };
struct SearchResult {
    Outcome outcome;
    Board board;
    SearchStats stats;
};
using Rank = std::function<std::vector<Integer>(const Encoding &, std::size_t, Session &)>;
using Observe = std::function<void(const std::string &, const Board &, std::size_t, const SearchStats &)>;
SearchResult block_search(Shape, const Board &, std::size_t cells, std::size_t qubit_budget,
                          const std::optional<Integer> &max_search_nodes, std::size_t proposal_rounds,
                          std::optional<double> conflict_budget, const Rank &, const Observe &observe = {}, optimization::Policy policy = {});
} // namespace carrier::demo::sudoku
