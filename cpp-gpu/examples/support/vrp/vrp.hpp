#include "../../../src/contraction/deferred/back/qaoa-prefix-reuse/proxy.hpp"
#pragma once
#include "../optimization/sampling_seed.hpp"
#include "../optimization/distance_pairing.hpp"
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

namespace vrp {
using carrier::Integer;
using carrier::Real;
struct Options {
    std::optional<bool> indexed_rng;
    optimization::SolverMode solver = optimization::SolverMode::qaoa;
    std::size_t customers = 20, vehicles = 4, qubits = 4, iterations = 30, depth = 1;
    std::size_t pair_near_percent = 75;
    Integer capacity = 0, demand_max = 5, shots = 16, seed = 42;
};
struct Customer {
    Real x, y;
    Integer demand;
};
using Route = std::vector<std::size_t>;
using Solution = std::vector<Route>;
class Problem {
  public:
    Options options;
    std::vector<Customer> customers;
    Integer capacity;
    Solution initial;
    explicit Problem(Options config, boost::random::mt19937 &random)
        : options(config), initial(config.vehicles) {
        customers.push_back({Real(50), Real(50), Integer(0)});
        for (std::size_t i = 0; i < config.customers; ++i) {
            // Integer grid and rejection sampling make all precision variants share the instance.
            boost::random::uniform_int_distribution<unsigned> coordinate(0, 100);
            boost::random::uniform_int_distribution<unsigned> demand_draw(
                0, (config.demand_max - 1).convert_to<unsigned>());
            Integer demand = 1 + Integer(demand_draw(random));
            customers.push_back({Real(coordinate(random)), Real(coordinate(random)), demand});
            initial[i % config.vehicles].push_back(i + 1);
        }
        capacity = config.capacity;
        Integer needed = 0;
        for (const auto &route : initial) {
            const Integer value = load(route);
            if (value > needed)
                needed = value;
        }
        if (capacity == 0)
            capacity = needed;
        if (needed > capacity)
            throw std::invalid_argument(
                "capacity cannot fit the generated seed routes; increase --capacity or use 0 (automatic)");
    }
    Integer load(const Route &route) const {
        Integer n = 0;
        for (auto c : route)
            n += customers.at(c).demand;
        return n;
    }
    Real distance(std::size_t a, std::size_t b) const {
        Real dx = customers[a].x - customers[b].x, dy = customers[a].y - customers[b].y;
        return sqrt(Real(dx * dx + dy * dy));
    }
    Real cost(const Solution &solution) const {
        Real total = 0;
        for (const auto &route : solution) {
            std::size_t prev = 0;
            for (auto c : route) {
                total += distance(prev, c);
                prev = c;
            }
            total += distance(prev, 0);
        }
        return total;
    }
    bool valid(const Solution &solution) const {
        if (solution.size() != options.vehicles)
            return false;
        std::vector<bool> seen(customers.size());
        seen[0] = true;
        for (const auto &route : solution) {
            for (auto c : route) {
                if (c == 0 || c >= seen.size() || seen[c])
                    return false;
                seen[c] = true;
            }
            if (load(route) > capacity)
                return false;
        }
        return std::all_of(seen.begin(), seen.end(), [](bool v) { return v; });
    }
};
class Solver {
    const Problem &problem;
    boost::random::mt19937 &random;
    carrier::optimization::Policy optimizations_;
    std::vector<Real> distances;
    Real distance(std::size_t a, std::size_t b) const { return distances[a * problem.customers.size() + b]; }
    Real route_cost(const Solution& solution) const {
        Real total=0;
        for(const auto& route:solution){std::size_t previous=0;for(auto c:route){total+=distance(previous,c);previous=c;}total+=distance(previous,0);}
        return total;
    }
    std::size_t pick(std::size_t n) {
        boost::random::uniform_int_distribution<std::size_t> d(0, n - 1);
        return d(random);
    }
    bool classical_step(Solution &best, Real &best_cost, Integer &evaluated) {
        auto candidate = best;
        if (!optimization::improve_routes(
                candidate, [&](auto a, auto b) { return distance(a, b); },
                [&](auto c) { return problem.customers[c].demand; }, problem.capacity, evaluated,optimizations_))
            return false;
        const Real cost = route_cost(candidate);
        if (cost >= best_cost)
            return false;
        best = std::move(candidate);
        best_cost = cost;
        return true;
    }

  public:
    Solver(const Problem &p, boost::random::mt19937 &r,carrier::optimization::Policy policy={}) : problem(p), random(r), optimizations_(p.options.indexed_rng?policy.with("0059",*p.options.indexed_rng):policy) {

        const auto n = p.customers.size();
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
        Real best_cost = route_cost(best);
        std::cout << "initial_distance=" << best_cost << std::endl;
        const Real pi = acos(Real(-1));
        Integer quantum_batches = 0, classical_passes = 0, moves_evaluated = 0;
        bool local_optimum = false;
        std::map<std::size_t,std::unique_ptr<carrier::optimization::QaoaPrefix>> prefixes;
        std::vector<carrier::Gate> mixer;

        for (std::size_t iteration = 0; iteration < o.iterations; ++iteration) {
            std::size_t sampled_candidates = 0;
            if (o.solver != optimization::SolverMode::classical) {
                ++quantum_batches;
                const auto incumbent=best;
                std::vector<std::size_t> flat{0},owner{best.size()},slots;
                for(std::size_t route=0;route<best.size();++route) {
                    for(auto customer:best[route]) {slots.push_back(flat.size());flat.push_back(customer);owner.push_back(route);}
                    flat.push_back(0);owner.push_back(best.size());
                }
                for(std::size_t i=slots.size();i>1;--i)std::swap(slots[i-1],slots[pick(i)]);
                std::vector<std::pair<std::size_t,std::size_t>> pairs;
                std::vector<bool> used(flat.size(),false);
                for(std::size_t i=0;i<slots.size() && pairs.size()<o.qubits;++i) {
                    const auto a=slots[i];if(used[a])continue;
                    const auto j=optimization::distance_partner(slots,i+1,slots.size(),a,o.pair_near_percent,
                        [&](auto x,auto y){return !used[y] && (owner[x]==owner[y] || problem.customers[flat[x]].demand==problem.customers[flat[y]].demand);},
                        [&](auto x,auto y){return distance(flat[x],flat[y]);},[&](auto n){return pick(n);});
                    if(j<slots.size()){const auto b=slots[j];pairs.emplace_back(a,b);used[a]=used[b]=true;}

                }
                const auto qubits=pairs.size();
                optimization::SwapCost cost_model(flat,std::move(pairs),[&](auto a,auto b){return distance(a,b);});
                auto energies=cost_model.energies;
                Real scale=0;for(const auto& [mask,value]:energies)if(mask!=0)scale+=abs(value);
                energies.erase(Integer(0));
                for(auto& [mask,value]:energies){(void)mask;value=scale>0?Real(-pi*value/(4*scale)):Real(0);}
                std::cout << "phase_terms=" << energies.size() << " active_qubits=" << qubits << '\n';
                if(qubits) {
                auto& prefix=prefixes[qubits];
                if(!prefix)prefix=std::make_unique<carrier::optimization::QaoaPrefix>(qubits,optimizations_);
                while(mixer.size()<qubits)mixer.push_back(carrier::GateLibrary::make("rx",{Integer(mixer.size())},{Real(-pi/2)},optimizations_));
                auto session = prefix->get().session();
                for (std::size_t layer = 0; layer < o.depth; ++layer) {
                    session.walsh_phase(energies);
                    for (std::size_t q = 0; q < qubits; ++q)
                        session.gate(mixer[q]);
                    session.end_layer();
                }
                auto state = session.compile();
                const auto sampled = state.sample(o.shots, optimization::sampling_seed(random));
                auto decoded=flat;
                for (const auto &[key, count] : sampled.counts) {
                    (void)count;cost_model.apply(decoded,key);
                    Real exact_cost=0;
                    for(std::size_t i=1;i<decoded.size();++i)exact_cost+=distance(decoded[i-1],decoded[i]);
                    ++moves_evaluated;
                    if(exact_cost<best_cost) {
                        auto candidate=incumbent;std::size_t offset=1;
                        for(auto& route:candidate){for(auto& customer:route)customer=decoded[offset++];++offset;}
                        best=std::move(candidate);best_cost=exact_cost;
                    }
                    cost_model.apply(decoded,key);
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
            if (o.solver == optimization::SolverMode::classical && local_optimum)
                break;
        }
        std::cout << "quantum_batches=" << quantum_batches << " classical_passes=" << classical_passes
                  << " moves_evaluated=" << moves_evaluated
                  << " local_optimum_checked=" << (local_optimum ? "true" : "false") << std::endl;
        if (!problem.valid(best))
            throw std::logic_error("invalid final CVRP solution");
        std::cout << "final_distance=" << best_cost << " valid=true\n";
        for (std::size_t v = 0; v < best.size(); ++v) {
            std::cout << "vehicle=" << v + 1 << " load=" << problem.load(best[v]) << " route=0";
            for (auto c : best[v])
                std::cout << ',' << c;
            std::cout << ",0\n";
        }
        return best;
    }
};
} // namespace vrp
