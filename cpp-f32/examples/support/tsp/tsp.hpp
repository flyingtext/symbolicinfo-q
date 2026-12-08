#include "../../../src/contraction/deferred/back/qaoa-prefix-reuse/proxy.hpp"
#pragma once
#include "../optimization/sampling_seed.hpp"
#include "../optimization/distance_pairing.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "../optimization/swap_cost.hpp"
#include "../optimization/routing_moves.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "../optimization/local_search.hpp"
#include "../optimization/solver_mode.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <algorithm>
#include <boost/random/mersenne_twister.hpp>
#include <boost/random/seed_seq.hpp>
#include <boost/random/uniform_int_distribution.hpp>
#include <chrono>
#include <iostream>
#include <numeric>
#include <limits>
namespace tsp {
using carrier::Integer;
using carrier::Real;
struct Options {
    std::optional<bool> indexed_rng;
    optimization::SolverMode solver = optimization::SolverMode::qaoa;
    std::size_t cities = 20, qubits = 4, iterations = 30, depth = 1, pair_window = 0;
    Integer shots = 16, seed = 42;
    std::size_t pair_near_percent = 75;
    bool timings = false;
    std::size_t active_qubits() const {
        if (solver == optimization::SolverMode::classical) return 0;
        if (qubits == 0) throw std::invalid_argument("qubits must be positive");
        return std::min(qubits, cities ? (cities-1)/2 : 0);
    }

};
struct City {
    Real x, y;
};
using Solution = std::vector<std::size_t>;
class Problem {
  public:
    Options options;
    std::vector<City> cities;
    Solution initial;
    explicit Problem(Options config, boost::random::mt19937 &random)
        : options(config), initial(config.cities) {
        boost::random::uniform_int_distribution<unsigned> coordinate(0, 100);
        for (std::size_t i = 0; i < config.cities; ++i)
            cities.push_back({Real(coordinate(random)), Real(coordinate(random))});
        std::iota(initial.begin(), initial.end(), std::size_t(0));
    }
    Real distance(std::size_t a, std::size_t b) const {
        Real dx = cities[a].x - cities[b].x, dy = cities[a].y - cities[b].y;
        return sqrt(Real(dx * dx + dy * dy));
    }
    Real cost(const Solution &tour) const {
        Real total = 0;
        for (std::size_t i = 0; i < tour.size(); ++i)
            total += distance(tour[i], tour[(i + 1) % tour.size()]);
        return total;
    }
    bool valid(const Solution &tour) const {
        if (tour.size() != cities.size() || tour.empty() || tour.front() != 0)
            return false;
        std::vector<bool> seen(cities.size());
        for (auto city : tour) {
            if (city >= seen.size() || seen[city])
                return false;
            seen[city] = true;
        }
        return true;
    }
};
using SwapCost = optimization::SwapCost;
class Solver {
    const Problem &problem;
    boost::random::mt19937 &random;
    carrier::optimization::Policy optimizations_;
    std::vector<Real> distances;
    Real distance(std::size_t a, std::size_t b) const { return distances[a * problem.cities.size() + b]; }
    Real tour_cost(const Solution& tour) const {
        Real total=0;
        for(std::size_t i=0;i<tour.size();++i)total+=distance(tour[i],tour[(i+1)%tour.size()]);
        return total;
    }
    std::size_t pick(std::size_t n) {
        boost::random::uniform_int_distribution<std::size_t> d(0, n - 1);
        return d(random);
    }
    bool classical_step(Solution &best, Real &best_cost, Integer &evaluated) {
        std::vector<std::vector<std::size_t>> routes{std::vector<std::size_t>(best.begin() + 1, best.end())};
        if (!optimization::improve_routes(
                routes, [&](auto a, auto b) { return distance(a, b); }, [](auto) { return Integer(0); },
                Integer(0), evaluated,optimizations_))
            return false;
        Solution candidate{0};
        candidate.insert(candidate.end(), routes[0].begin(), routes[0].end());
        const Real cost = tour_cost(candidate);
        if (cost >= best_cost)
            return false;
        best = std::move(candidate);
        best_cost = cost;
        return true;
    }

  public:
    Solver(const Problem &p, boost::random::mt19937 &r,carrier::optimization::Policy policy={}) : problem(p), random(r), optimizations_(p.options.indexed_rng?policy.with("0059",*p.options.indexed_rng):policy) {

        const auto n = p.cities.size();
        if (n > distances.max_size() / n)
            throw std::length_error("distance matrix too large");
        distances.resize(n * n);
        carrier::optimization::route_work(optimizations_).execute({n,sizeof(Real)>8?16:128,[&](std::size_t a){
            for (std::size_t b = 0; b < a; ++b)
                distances[a * n + b] = distances[b * n + a] = p.distance(a, b);
        }});
    }
    Solution run() {
        const auto &o = problem.options;
        if(o.solver!=optimization::SolverMode::classical && o.pair_near_percent>100)
            throw std::invalid_argument("pair-near-percent must be in 0..100");
        Solution best = problem.initial;
        Real best_cost = tour_cost(best);
        std::cout << "initial_distance=" << best_cost << std::endl;
        const auto qubits = o.active_qubits();
        if(o.solver!=optimization::SolverMode::classical && o.pair_window && (o.pair_window<2 || o.pair_window%2))
            throw std::invalid_argument("pair-window must be 0 or an even integer >=2");
        const Real pi = acos(Real(-1));
        std::optional<carrier::optimization::QaoaPrefix> qaoa_prefix;
        if(qubits) qaoa_prefix.emplace(qubits,optimizations_);
        std::vector<carrier::Gate> mixer;
        if(o.solver!=optimization::SolverMode::classical)
            for(std::size_t q=0;q<qubits;++q)
                mixer.push_back(carrier::GateLibrary::make("rx", {Integer(q)}, {Real(-pi/2)}, optimizations_));
        Integer quantum_batches = 0, classical_passes = 0, moves_evaluated = 0;
        bool local_optimum = false;
        for (std::size_t iteration = 0; iteration < o.iterations; ++iteration) {
            const auto iteration_start=std::chrono::steady_clock::now();
            double prepare_s=0,compile_s=0,sample_s=0;
            std::size_t sampled_candidates = 0;
            if (o.solver != optimization::SolverMode::classical) {
                ++quantum_batches;
                std::vector<std::size_t> positions(best.size()-1);
                std::iota(positions.begin(),positions.end(),std::size_t(1));
                // Bound the interaction width by pairing within contiguous windows.
                // Even staggered boundaries let neighboring windows communicate
                // across rounds without introducing a wraparound long-range pair.
                auto shuffle_window=[&](std::size_t begin,std::size_t end) {
                    for(std::size_t i=end-begin;i>1;--i)std::swap(positions[begin+i-1],positions[begin+pick(i)]);
                    for(auto i=begin;i+1<end;i+=2) {
                        const auto partner=optimization::distance_partner(positions,i+1,end,positions[i],o.pair_near_percent,
                            [](auto,auto){return true;},[&](auto a,auto b){return distance(best[a],best[b]);},[&](auto n){return pick(n);});
                        std::swap(positions[i+1],positions[partner]);
                    }
                };
                if(o.pair_window==0)shuffle_window(0,positions.size());
                else {
                    std::size_t begin=std::min(positions.size(),2*(iteration%(o.pair_window/2)));
                    shuffle_window(0,begin);
                    while(begin<positions.size()) {
                        const auto end=begin+std::min(o.pair_window,positions.size()-begin);
                        shuffle_window(begin,end);begin=end;
                    }
                }
                std::vector<std::pair<std::size_t,std::size_t>> pairs;
                std::vector<std::size_t> selected;
                const auto available=positions.size()/2;
                if(o.pair_window && qubits<available) {
                    selected.resize(available);std::iota(selected.begin(),selected.end(),std::size_t(0));
                    for(std::size_t i=available;i>1;--i)std::swap(selected[i-1],selected[pick(i)]);
                    selected.resize(qubits);std::sort(selected.begin(),selected.end());
                } else {selected.resize(qubits);std::iota(selected.begin(),selected.end(),std::size_t(0));}
                for(auto q:selected)pairs.emplace_back(positions[2*q],positions[2*q+1]);
                SwapCost cost_model(best,std::move(pairs),[&](auto a,auto b){return distance(a,b);});
                auto energies=cost_model.energies;
                // Normalize using a coefficient bound, without scanning assignments.
                Real scale=0;for(const auto& [mask,value]:energies)if(mask!=0)scale+=abs(value);
                energies.erase(Integer(0)); // global phase does not affect samples
                for(auto& [mask,value]:energies) { (void)mask;value=scale>0?Real(-pi*value/(4*scale)):Real(0); }
                std::cout << "phase_terms=" << energies.size() << " active_qubits=" << qubits << '\n';
                if(qubits) {
                auto session = qaoa_prefix->get().session();
                for (std::size_t layer = 0; layer < o.depth; ++layer) {
                    session.walsh_phase(energies);
                    for (const auto& gate : mixer) session.gate(gate);
                    session.end_layer();
                }
                const auto compile_start=std::chrono::steady_clock::now();
                prepare_s=std::chrono::duration<double>(compile_start-iteration_start).count();
                auto state = session.compile();
                const auto compile_end=std::chrono::steady_clock::now();
                compile_s=std::chrono::duration<double>(compile_end-compile_start).count();
                const auto sample_start=std::chrono::steady_clock::now();

                if(o.timings)std::cout << "prepare_s=" << prepare_s << " compile_s=" << compile_s << std::endl;
                auto distribution=state.distribution();
                auto sampler=state.sampling().sampler(distribution,optimization::sampling_seed(random));
                const auto sampled = sampler.sample(o.shots);
                sample_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-sample_start).count();
                if(o.timings) {
                    const auto plan=distribution.chain_sampling_plan();
                    if(plan)std::cout << "phase_plan_candidate=" << (plan->uses_vertex_frontier()?"vertex_frontier":"block_chain")
                        << " plan_width=" << plan->block_width() << " plan_workspace_bytes=" << plan->workspace_bytes() << '\n';
                    else std::cout << "phase_plan_candidate=general\n";
                }
                auto candidate=best;
                for (const auto &[key, count] : sampled.counts) {
                    (void)count;
                    cost_model.apply(candidate,key);
                    const Real exact_cost=tour_cost(candidate);
                    ++moves_evaluated;
                    if(exact_cost<best_cost){best=candidate;best_cost=exact_cost;}
                    cost_model.apply(candidate,key);
                }
                sampled_candidates = sampled.counts.size();
                }

            }
            if (o.solver != optimization::SolverMode::qaoa) {
                ++classical_passes;
                local_optimum = !classical_step(best, best_cost, moves_evaluated);
            }
            std::cout << "iteration=" << iteration + 1 << " distance=" << best_cost
                      << " sampled_candidates=" << sampled_candidates << '\n';
            if(iteration==0)std::cout.flush();
            if(o.timings)std::cout << "sample_s=" << sample_s << " iteration_s="
                << std::chrono::duration<double>(std::chrono::steady_clock::now()-iteration_start).count() << std::endl;
            if (o.solver == optimization::SolverMode::classical && local_optimum)
                break;
        }
        std::cout << "quantum_batches=" << quantum_batches << " classical_passes=" << classical_passes
                  << " moves_evaluated=" << moves_evaluated
                  << " local_optimum_checked=" << (local_optimum ? "true" : "false") << std::endl;
        if (!problem.valid(best))
            throw std::logic_error("invalid final TSP tour");
        std::cout << "final_distance=" << best_cost << " valid=true\n";
        std::cout << "route=";
        for (auto city : best)
            std::cout << city << ',';
        std::cout << "0\n";
        return best;
    }
};
} // namespace tsp
