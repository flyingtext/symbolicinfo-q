#include "../../../src/dynamics/dynamics/middle/parallel-route-search/command.hpp"
#pragma once
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <vector>
namespace optimization {
// Routes omit depot 0. Evaluate only changed edges; materialize the winning move once.
template <class Distance, class Demand>
bool improve_routes(std::vector<std::vector<std::size_t>> &routes, Distance distance, Demand demand,
                    const carrier::Integer &capacity, carrier::Integer &evaluated, carrier::optimization::Policy policy={}) {
    using carrier::Integer;
    using carrier::Real;
    std::vector<Integer> loads(routes.size());
    for (std::size_t a = 0; a < routes.size(); ++a)
        for (auto c : routes[a])
            loads[a] += demand(c);
    Real scale = 1;
    for (const auto &route : routes)
        for (auto city : route) {
            const Real d = distance(0, city);
            if (d > scale)
                scale = d;
        }
    const Real threshold=-Real(16)*std::numeric_limits<Real>::epsilon()*scale;
    struct Move {int kind=0;std::size_t a=0,i=0,b=0,j=0;};
    struct Candidate {Real delta;Move move;Integer evaluated=0;};
    std::vector<std::pair<std::size_t,std::size_t>> origins;
    for(std::size_t a=0;a<routes.size();++a)for(std::size_t i=0;i<routes[a].size();++i)origins.emplace_back(a,i);
    std::vector<Candidate> candidates(origins.size(),Candidate{threshold,{}});
    auto node = [&](std::size_t a, std::size_t k) {
        return k == 0 || k > routes[a].size() ? std::size_t(0) : routes[a][k - 1];
    };
    carrier::optimization::route_work(policy).execute({origins.size(),sizeof(Real)>8?16:128,[&](std::size_t origin){
            const auto [a,i]=origins[origin];auto& candidate=candidates[origin];
            auto consider=[&](Real delta,int kind,std::size_t aa,std::size_t ii,std::size_t bb,std::size_t jj) {
                ++candidate.evaluated;if(delta<candidate.delta){candidate.delta=delta;candidate.move={kind,aa,ii,bb,jj};}
            };
            auto x = routes[a][i], prev = node(a, i), next = node(a, i + 2);
            for (std::size_t j = i + 1; j < routes[a].size(); ++j) {
                auto y = routes[a][j], after = node(a, j + 2);
                consider(
                    Real(distance(prev, y) + distance(x, after) - distance(prev, x) - distance(y, after)), 1,
                    a, i, a, j);
            }
            for (std::size_t b = 0; b < routes.size(); ++b) {
                for (std::size_t j = 0; j < routes[b].size(); ++j)
                    if (a < b || (a == b && i < j)) {
                        auto y = routes[b][j];
                        if (a != b && (loads[a] - demand(x) + demand(y) > capacity ||
                                       loads[b] - demand(y) + demand(x) > capacity))
                            continue;
                        Real delta = 0;
                        if (a == b) {
                            std::array<std::size_t, 4> edges{i, i + 1, j, j + 1};
                            std::sort(edges.begin(), edges.end());
                            auto changed = [&](std::size_t k) {
                                return k == i + 1 ? y : k == j + 1 ? x : node(a, k);
                            };
                            for (std::size_t e = 0; e < edges.size(); ++e)
                                if (e == 0 || edges[e] != edges[e - 1]) {
                                    auto k = edges[e];
                                    delta += distance(changed(k), changed(k + 1)) -
                                             distance(node(a, k), node(a, k + 1));
                                }
                        } else {
                            auto p = node(b, j), n = node(b, j + 2);
                            delta = distance(prev, y) + distance(y, next) + distance(p, x) + distance(x, n) -
                                    distance(prev, x) - distance(x, next) - distance(p, y) - distance(y, n);
                        }
                        consider(delta, 2, a, i, b, j);
                    }
                if (a != b && loads[b] + demand(x) > capacity)
                    continue;
                const auto length = routes[b].size() - (a == b ? 1 : 0);
                auto shortened = [&](std::size_t k) {
                    if (k == 0 || k > length)
                        return std::size_t(0);
                    auto index = k - 1;
                    if (a == b && index >= i)
                        ++index;
                    return routes[b][index];
                };
                for (std::size_t j = 0; j <= length; ++j) {
                    if (a == b && j == i)
                        continue;
                    auto p = shortened(j), n = shortened(j + 1);
                    consider(Real(distance(prev, next) - distance(prev, x) - distance(x, next) +
                                  distance(p, x) + distance(x, n) - distance(p, n)),
                             3, a, i, b, j);
                }
            }
            }});
    Real best_delta=threshold;Move winner;
    for(const auto& candidate:candidates){evaluated+=candidate.evaluated;if(candidate.delta<best_delta){best_delta=candidate.delta;winner=candidate.move;}}
    if (winner.kind == 0)
        return false;
    auto [kind, a, i, b, j] = winner;
    if (kind == 1)
        std::reverse(routes[a].begin() + i, routes[a].begin() + j + 1);
    else if (kind == 2)
        std::swap(routes[a][i], routes[b][j]);
    else {
        auto x = routes[a][i];
        routes[a].erase(routes[a].begin() + i);
        routes[b].insert(routes[b].begin() + j, x);
    }
    return true;
}
} // namespace optimization
