#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <set>
#include <vector>
#include <bitset>
#include <map>
#include <mutex>
#include "carrier/common/execution/parallel.hpp"
namespace carrier::detail {
struct GraphFrontierOrder {
    std::vector<std::size_t> vertices;
    std::size_t work=std::numeric_limits<std::size_t>::max(),width=0;
};
// Compare bounded greedy vertex-separation orders. Input adjacency is the
// primal graph (hyperedges form cliques); no edge or variable is discarded.
inline GraphFrontierOrder graph_frontier_order(const std::vector<std::set<std::size_t>>& adjacent,
                                              std::size_t frontier_limit, optimization::Policy policy={}) {
    const auto n=adjacent.size();GraphFrontierOrder result;
    if(n>128 || !frontier_limit)return result;
    using Key=std::pair<std::vector<std::set<std::size_t>>,std::size_t>;
    static std::mutex cache_mutex;
    static std::map<Key,GraphFrontierOrder> cache;
    const Key key{adjacent,frontier_limit};
    if(policy.enabled("0047")) {
        std::lock_guard lock(cache_mutex);
        if(auto it=cache.find(key);it!=cache.end())return it->second;
    }
    std::vector<std::bitset<128>> neighbours(n);
    for(std::size_t q=0;q<n;++q)for(auto r:adjacent[q])neighbours[q].set(r);
    std::vector<GraphFrontierOrder> trials(std::min(n,std::size_t(32)));
    Parallel::for_each_cooperative(trials.size(),1,[&](std::size_t trial) {
        std::bitset<128> done,live;
        std::vector<std::size_t> sequence;sequence.reserve(n);
        std::size_t width=0,cost=0,live_count=0;
        for(std::size_t step=0;step<n;++step) {
            std::size_t chosen=n,chosen_width=n+1,chosen_degree=n+1;
            for(std::size_t offset=0;offset<n;++offset) {
                const auto q=(offset+trial)%n;if(done[q])continue;
                const auto remaining=neighbours[q]&~done;
                const auto expanded=live_count+!live[q]+(remaining&~live).count();
                const auto degree=remaining.count();
                if(expanded<chosen_width || (expanded==chosen_width && degree<chosen_degree)) {
                    chosen=q;chosen_width=expanded;chosen_degree=degree;
                }
            }
            if(chosen_width>=frontier_limit || chosen_width>=std::numeric_limits<std::size_t>::digits)return;
            const auto work=std::size_t(1)<<chosen_width;
            if(cost>std::numeric_limits<std::size_t>::max()-work)return;
            cost+=work;width=std::max(width,chosen_width);sequence.push_back(chosen);
            live|=neighbours[chosen]&~done;
            done.set(chosen);live.reset(chosen);live_count=chosen_width-1;
        }
        trials[trial]={std::move(sequence),cost,width};
    },policy);
    // Stable reduction preserves the previous tie-breaking and sample bit order.
    for(auto& trial:trials)if(trial.work<result.work)result=std::move(trial);
    if(policy.enabled("0047")) {
        std::lock_guard lock(cache_mutex);
        if(cache.size()>=16)cache.erase(cache.begin());
        cache.insert_or_assign(key,result);
    }
    return result;
}
}
