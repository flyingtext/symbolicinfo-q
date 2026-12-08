#include "search.hpp"
#include <chrono>
#include <iostream>
#include <thread>
namespace carrier::demo::sudoku {
namespace {
std::size_t saturated_add(std::size_t a, std::size_t b) { return b > unlimited - a ? unlimited : a + b; }
std::size_t checked_add(std::size_t a, std::size_t b) {
    if (b > unlimited - a)
        throw std::overflow_error("shot count overflow");
    return a + b;
}
StreamStats display_stats(StreamStats s) {
    s.candidates.clear();
    return s;
}
void phase(Display *d, const std::string &s, std::size_t c = 0, std::size_t t = 0) {
    if (d)
        d->phase(s, c, t);
}
} // namespace
void sort_probabilities(WeightedKeys &keys) {
    std::sort(keys.begin(), keys.end(), [](const auto &a, const auto &b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
}
void StreamStats::record(const Encoding &e, const Integer &key, Real p) {
    const auto cost = e.cost(key);
    energy += p * cost;
    if (!e.valid_codes(key))
        invalid += p;
    else if (cost > 0)
        conflict += p;
    if (p > 0 && cost == 0 && e.viable(key)) {
        success += p;
        candidates.emplace_back(key, p);
    } else if (p > 0 && cost == 0 && e.valid_codes(key))
        propagation += p;
    top.emplace_back(key, p);
    sort_probabilities(top);
    if (top.size() > 5)
        top.resize(5);
}
StreamStats evaluate_stream(const Encoding &e, const CostCircuit &c, const Angles &a, Display *display) {
    if (display)
        display->preparing(e);
    const auto snapshot = c.prepare(
        a, false, [&](const auto &label, auto done, auto total) { phase(display, label, done, total); });
    StreamStats result;
    Real norm = 0;
    const Integer end = Integer(1) << e.qubits;
    for (Integer key = 0; key < end; ++key) {
        phase(display, "Evaluating exact probabilities");
        if (display && e.valid_codes(key))
            display->checking(key, 0, 0);
        const auto z = snapshot.amplitude(key).complex();
        const Real p = z.real * z.real + z.imag * z.imag;
        norm += p;
        result.record(e, key, p);
        if (display && e.valid_codes(key))
            display->checked(!result.candidates.empty() && result.candidates.back().first == key, false,
                             false);
    }
    if (!std::isfinite(norm) || std::abs(norm - 1) > 2e-5f)
        throw std::runtime_error("invalid state norm " + std::to_string(norm));
    sort_probabilities(result.candidates);
    return result;
}
Optimized optimize_pass(Angles angles, std::size_t sweeps, bool initialize, bool stop,
                        const std::function<StreamStats(const Angles &)> &evaluate,
                        const std::function<void(std::size_t, const StreamStats &)> &observe) {
    std::optional<StreamStats> uniform;
    auto report = [&](auto n, const auto &s) {
        if (observe)
            observe(n, s);
    };
    if (initialize) {
        Angles zeros(angles.size(), {0, 0});
        uniform = evaluate(zeros);
        if (stop && !uniform->candidates.empty()) {
            report(1, *uniform);
            return {zeros, *uniform, 1};
        }
    }
    auto best = evaluate(angles);
    std::size_t evaluations = initialize ? 2 : 1;
    if (stop && !best.candidates.empty()) {
        report(evaluations, best);
        return {angles, best, evaluations};
    }
    if (uniform && uniform->energy < best.energy) {
        best = *uniform;
        std::fill(angles.begin(), angles.end(), std::array<Real, 2>{0, 0});
    }
    report(evaluations, best);
    for (std::size_t sweep = 0; sweep < sweeps; ++sweep)
        for (std::size_t layer = 0; layer < angles.size(); ++layer)
            for (std::size_t p = 0; p < 2; ++p) {
                auto original = angles[layer][p], selected = original;
                const auto step = std::ldexp(p == 0 ? 0.08f : 0.2f, -int(sweep));
                for (Real direction : {-1.0f, 1.0f}) {
                    angles[layer][p] = original + direction * step;
                    auto candidate = evaluate(angles);
                    ++evaluations;
                    if (stop && !candidate.candidates.empty()) {
                        report(evaluations, candidate);
                        return {angles, candidate, evaluations};
                    }
                    if (candidate.energy < best.energy) {
                        best = std::move(candidate);
                        selected = angles[layer][p];
                    }
                }
                angles[layer][p] = selected;
                report(evaluations, best);
            }
    return {angles, best, evaluations};
}
StreamStats SampledSetting::merge(const Encoding &e, const std::map<Integer, std::size_t> &counts,
                                  const std::set<Integer> &excluded, Display *display) {
    WeightedKeys candidates;
    std::size_t index = 0;
    for (const auto &[key, count] : counts) {
        if (display)
            display->checking(key, index++, counts.size());
        auto [it, inserted] = observations.try_emplace(key);
        auto &o = it->second;
        if (inserted) {
            o.cost = e.cost(key);
            o.viable = o.cost == 0 && e.viable(key);
            o.invalid = !e.valid_codes(key);
        }
        o.count = checked_add(o.count, count);
        completed = checked_add(completed, count);
        if (o.invalid)
            invalid_shots += count;
        else if (o.cost > 0)
            conflict_shots += count;
        else if (!o.viable)
            propagation_shots += count;
        weighted_cost += o.cost * Real(count);
        if (o.viable) {
            viable_shots += count;
            if (!excluded.contains(key))
                candidates.emplace_back(key, Real(o.count));
        }
        if (display)
            display->checked(o.viable, excluded.contains(key), !inserted);
        auto found = std::find_if(top.begin(), top.end(), [&](const auto &p) { return p.first == key; });
        if (found != top.end())
            found->second = o.count;
        else if (top.size() < 5 || o.count > top.back().second ||
                 (o.count == top.back().second && key < top.back().first))
            top.emplace_back(key, o.count);
        else
            continue;
        std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
        if (top.size() > 5)
            top.resize(5);
    }
    if (!completed)
        throw std::logic_error("empty shot assessment");
    const auto total = Real(completed);
    StreamStats stats{weighted_cost / total,
                      Real(viable_shots) / total,
                      Real(invalid_shots) / total,
                      Real(conflict_shots) / total,
                      Real(propagation_shots) / total,
                      {},
                      {}};
    for (const auto &[key, count] : top)
        stats.top.emplace_back(key, Real(count) / total);
    for (auto &[key, count] : candidates)
        stats.candidates.emplace_back(key, count / total);
    sort_probabilities(stats.candidates);
    return stats;
}
bool SampledSetting::assessment_ready(std::size_t shots) const {
    const auto begin = assessment_end > shots ? assessment_end - shots : 0;
    return completed >= assessment_end ||
           (completed >= saturated_add(begin, std::min<std::size_t>(shots, 1024)) && viable_shots == 0 &&
            double(conflict_shots + propagation_shots) / double(std::max<std::size_t>(completed, 1)) >= 0.5);
}
bool SampledSetting::all_codes_observed(const Encoding &e) const {
    Integer count = 1;
    for (const auto &c : e.choices)
        count *= c.values.size();
    std::size_t actual = 0;
    for (const auto &[key, o] : observations) {
        (void)o;
        actual += e.valid_codes(key);
    }
    return count == Integer(actual);
}
Angles IncrementalAngles::advance(const Angles &current, Real energy, std::size_t sweeps) {
    if (!best || energy < best->second)
        best = std::pair(current, energy);
    if (initial_pending) {
        initial_pending = false;
        return initial;
    }
    auto next = best->first;
    auto layer = (probe / 4) % next.size(), p = (probe / 2) % 2, sweep = probe / (next.size() * 4);
    const auto step = std::ldexp(p == 0 ? 0.08f : 0.2f, -int(sweep));
    next[layer][p] += probe % 2 == 0 ? -step : step;
    probe = (probe + 1) % (next.size() * 4 * std::max<std::size_t>(1, sweeps));
    return next;
}
StreamStats iterate_proposal(const Encoding &e, Session &session, std::size_t iteration,
                             const ProposalConfig &config, std::uint64_t &seed, std::size_t &evaluations,
                             Display *display) {
    if (!session) {
        if (display)
            display->preparing(e);
        if (config.verbose)
            std::cout << "Iteration " << iteration << " phase=build_cost_terms cells=" << e.choices.size()
                      << " qubits=" << e.qubits << "\nblock_cells=" << e.choices.size()
                      << " initial_conflict_bound=" << uniform_conflict_bound(e) << std::endl;
        ProposalSession prepared;
        prepared.circuit = CostCircuit::sparse(
            e, [&](const auto &label, auto done, auto total) { phase(display, label, done, total); });
        for (std::size_t i = 0; i < config.layers; ++i)
            prepared.angles.push_back({0.06f * Real(i + 1), -0.3f});
        session.emplace(std::move(prepared));
    }
    auto &s = *session;
    StreamStats result;
    if (config.shots) {
        if (!s.search) {
            s.search = IncrementalAngles{s.angles, !s.previous && config.sweeps > 0, {}, 0};
            if (s.search->initial_pending)
                std::fill(s.angles.begin(), s.angles.end(), std::array<Real, 2>{0, 0});
        }
        if (config.sweeps && s.sampled && s.sampled->assessment_ready(config.shots)) {
            auto &sampled = *s.sampled;
            auto next = s.search->advance(s.angles,
                                          (sampled.weighted_cost + 4 * Real(sampled.propagation_shots)) /
                                              Real(sampled.completed),
                                          config.sweeps);
            if (next != s.angles) {
                s.angles = std::move(next);
                s.sampled.reset();
            } else
                sampled.assessment_end = checked_add(sampled.completed, config.shots);
        }
        const bool reused = bool(s.sampled);
        const auto started = std::chrono::steady_clock::now();
        if (!reused) {
            phase(display, "Preparing sampler");
            SampledSetting setting;
            setting.assessment_end = config.shots;
            setting.sampler = std::make_unique<ShotSampler>(
                s.circuit, s.angles, config.backend, config.max_nodes,
                [&](const auto &label, auto done, auto total) { phase(display, label, done, total); });
            s.sampled.emplace(std::move(setting));
            ++s.preparations;
        }
        const auto prepared = std::chrono::steady_clock::now();
        auto &sampled = *s.sampled;
        const auto remaining = config.sweeps ? sampled.assessment_end - sampled.completed : config.shots;
        const auto probe =
            e.choices.size() > 1 && uniform_conflict_bound(e) == 0 ? std::size_t(128) : unlimited;
        const auto shots = std::min({config.shot_batch, remaining, probe});
        if (config.verbose)
            std::cout << "Iteration " << iteration
                      << " phase=" << (reused ? "additional_shots (reused sampler)" : "sample_new_angles")
                      << " batch_shots=" << shots << " setting_shots=" << sampled.completed
                      << " angle_budget=" << config.shots << std::endl;
        const auto counts =
            sampled.sampler->sample(shots, seed++, [&](const auto &label, auto done, auto total) {
                phase(display, label, done, total);
            });
        const auto sampled_at = std::chrono::steady_clock::now();
        ++evaluations;
        phase(display, "Checking candidates");
        result = sampled.merge(e, counts, s.excluded, display);
        s.no_progress_shots = result.candidates.empty() ? saturated_add(s.no_progress_shots, shots) : 0;
        if (config.verbose)
            std::cout
                << "Iteration " << iteration << " sampler_preparations=" << s.preparations
                << " prepare_ms=" << std::chrono::duration<double, std::milli>(prepared - started).count()
                << " sample_ms=" << std::chrono::duration<double, std::milli>(sampled_at - prepared).count()
                << " check_ms="
                << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sampled_at)
                       .count()
                << " elapsed_ms="
                << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                       .count()
                << " propagation_reject=" << result.propagation
                << " no_progress_shots=" << s.no_progress_shots << std::endl;
    } else {
        auto optimized = optimize_pass(
            s.angles, config.sweeps, !s.previous, true,
            [&](const auto &angles) {
                auto stats = evaluate_stream(e, s.circuit, angles, display);
                ++evaluations;
                std::erase_if(stats.candidates, [&](const auto &p) { return s.excluded.contains(p.first); });
                return stats;
            },
            [&](auto count, const auto &stats) {
                if (display)
                    display->publish(e, iteration, count, stats, s.previous, true);
            });
        s.angles = std::move(optimized.angles);
        result = std::move(optimized.stats);
    }
    if (display)
        display->publish(e, iteration, evaluations, result, s.previous, config.shots == 0);
    if (config.verbose) {
        std::cout << "Iteration " << iteration << " | "
                  << (config.shots ? "shot frequency estimate" : "exact probability")
                  << ", separate distribution per angle setting | expected_cost=" << result.energy
                  << " locally_viable=" << result.success << " new_candidates=" << result.candidates.size()
                  << '\n';
        if (s.previous)
            std::cout << "Previous iteration | expected_cost=" << s.previous->energy
                      << " locally_viable=" << s.previous->success << '\n';
        for (const auto &[key, p] : result.top)
            std::cout << "bitstring=" << bitstring_label(key) << ' '
                      << (config.shots ? "frequency=" : "probability=") << p << " cost=" << e.cost(key)
                      << '\n';
        std::cout
            << (result.candidates.empty()
                    ? "No new viable bitstring in this iteration; circuit and angles retained."
                    : "Observed viable bitstrings; validate the proposed branch before accepting a solution.")
            << std::endl;
    }
    s.previous = display_stats(result);
    if (config.live && config.delay_ms)
        std::this_thread::sleep_for(std::chrono::milliseconds(config.delay_ms));
    return result;
}
void BlockRecovery::restart() {
    active = true;
    advances = 0;
    required_advances = required_advances ? std::min<std::size_t>(required_advances * 2, 128) : 16;
}
bool BlockRecovery::advance(std::size_t &cells, std::size_t requested) {
    if (!active || cells >= requested)
        return false;
    if (++advances < required_advances)
        return false;
    advances = 0;
    cells = std::min(saturated_add(cells, cells), requested);
    return true;
}
namespace {
struct SearchFrame {
    Encoding encoding;
    std::vector<Integer> preferred;
    std::size_t next = 0;
    std::set<Integer> seen;
    std::size_t rounds = 1;
    Session session;
    std::optional<Board> next_board() {
        while (next < preferred.size()) {
            const auto &key = preferred[next++];
            if (session)
                session->excluded.insert(key);
            if (key < 0 || (key >> encoding.qubits) != 0)
                continue;
            if (auto b = encoding.decode(key))
                return b;
        }
        return {};
    }
};
std::vector<Integer> rank_adaptive(Encoding &e, Session &s, std::size_t round, std::size_t depth,
                                   SearchStats &stats, const Rank &rank, const Observe &observe) {
    for (;;) {
        std::string reason;
        try {
            auto candidates = rank(e, round, s);
            const auto threshold = uniform_conflict_bound(e) == 0 ? 128u : 4096u;
            const bool stalled = candidates.empty() && e.choices.size() > 1 && s &&
                                 s->no_progress_shots >= threshold && s->sampled &&
                                 !s->sampled->all_codes_observed(e);
            if (!stalled)
                return candidates;
            ++stats.stagnation_reductions;
            reason = "No new viable samples";
        } catch (const ResourceLimit &) {
            if (e.choices.size() <= 1)
                throw;
            reason = "DD budget";
        }
        const auto old = e.qubits;
        s.reset();
        e.choices.resize((e.choices.size() + 1) / 2);
        e.qubits = e.choices.back().offset + e.choices.back().bits;
        ++stats.reductions;
        if (observe)
            observe(reason + ": resized block " + std::to_string(old) + " -> " + std::to_string(e.qubits) +
                        " qubits (" + std::to_string(e.choices.size()) + " cells)",
                    e.base, depth, stats);
    }
}
} // namespace
SearchResult block_search(Shape shape, const Board &clues, std::size_t cells, std::size_t budget,
                          const std::optional<Integer> &max_nodes, std::size_t rounds,
                          std::optional<double> risk, const Rank &rank, const Observe &observer, optimization::Policy policy) {
    SearchStats stats;
    std::vector<SearchFrame> stack;
    std::optional<Board> pending = clues;
    std::size_t active_cells = cells, best_remaining = clues.size();
    BlockRecovery recovery;
    Integer last_progress = 0;
    auto observe = [&](const auto &event, const auto &board, auto depth) {
        if (observer)
            observer(event, board, depth, stats);
    };
    for (;;) {
        bool can_resample = std::any_of(stack.begin(), stack.end(),
                                        [](const auto &f) { return f.session && f.session->sampled; });
        if (rounds == 0 && (active_cells > 1 || can_resample) &&
            stats.nodes >= last_progress + (active_cells > 1 ? 16 : 256)) {
            const auto event = active_cells > 1 ? "Search plateau: restart with single-cell QAOA proposals"
                                                : "Search plateau: resample single-cell QAOA branches";
            active_cells = 1;
            recovery.restart();
            stack.clear();
            pending = clues;
            ++stats.fine_restarts;
            best_remaining = clues.size();
            last_progress = stats.nodes;
            observe(event, clues, 0);
        }
        if (pending) {
            auto board = std::move(*pending);
            pending.reset();
            if (max_nodes && stats.nodes >= *max_nodes)
                return {Outcome::budget_exceeded, {}, stats};
            ++stats.nodes;
            if (propagate(shape, board, policy)) {
                const auto remaining = std::size_t(std::count(board.begin(), board.end(), 0));
                if (remaining < best_remaining) {
                    best_remaining = remaining;
                    last_progress = stats.nodes;
                    if (!stack.empty() && recovery.advance(active_cells, cells)) {
                        ++stats.block_growths;
                        observe("Search recovery: grow next block to " + std::to_string(active_cells) +
                                    " cells",
                                board, stack.size());
                    }
                } else
                    recovery.interrupted();
                observe("propagate", board, stack.size());
                if (remaining == 0) {
                    if (shape.valid(board, clues))
                        return {Outcome::solved, std::move(board), stats};
                } else {
                    SearchFrame f{Encoding::local(shape, std::move(board), active_cells, budget, risk, policy),
                                  {},
                                  0,
                                  {},
                                  1,
                                  {}};
                    f.preferred =
                        rank_adaptive(f.encoding, f.session, 0, stack.size(), stats, rank, observer);
                    std::erase_if(f.preferred, [&](const auto &key) { return !f.seen.insert(key).second; });
                    ++stats.blocks;
                    stack.push_back(std::move(f));
                }
            } else {
                recovery.interrupted();
                ++stats.backtracks;
                observe("reject", board, stack.size());
            }
        }
        for (;;) {
            if (stack.empty())
                return {Outcome::candidates_exhausted, {}, stats};
            auto &f = stack.back();
            if (auto board = f.next_board()) {
                observe("try block", *board, stack.size());
                pending = std::move(board);
                break;
            }
            const bool all =
                f.session && f.session->sampled && f.session->sampled->all_codes_observed(f.encoding);
            if (!all && (!rounds || f.rounds < rounds)) {
                if (max_nodes && stats.nodes >= *max_nodes)
                    return {Outcome::budget_exceeded, {}, stats};
                observe("QAOA iteration: continue this circuit and track probabilities", f.encoding.base,
                        stack.size());
                const auto old = f.encoding.qubits;
                auto preferred =
                    rank_adaptive(f.encoding, f.session, f.rounds, stack.size(), stats, rank, observer);
                if (old != f.encoding.qubits)
                    f.seen.clear();
                std::erase_if(preferred, [&](const auto &key) { return !f.seen.insert(key).second; });
                f.preferred = std::move(preferred);
                f.next = 0;
                ++f.rounds;
                ++stats.retries;
                continue;
            }
            auto board = std::move(f.encoding.base);
            stack.pop_back();
            recovery.interrupted();
            ++stats.backtracks;
            observe("backtrack", board, stack.size());
        }
    }
}
} // namespace carrier::demo::sudoku
