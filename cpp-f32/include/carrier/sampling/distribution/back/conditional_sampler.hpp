#include "carrier/sampling/individual/back/forced-shot/proxy.hpp"
#pragma once
#include "carrier/sampling/distribution/back/shot_random.hpp"
#include "carrier/representation/distribution/middle/distribution.hpp"
#include "carrier/sampling/individual/back/sample_result.hpp"
#include <boost/random/mersenne_twister.hpp>
#include <mutex>
#include <future>
#include <list>

namespace carrier {
// Owns an immutable distribution snapshot, bounded prefix cache and private RNG.
// Calls on one sampler are serialized; independent samplers share no mutable state.
class ConditionalSampler final {
public:
    explicit ConditionalSampler(Distribution distribution, std::optional<Integer> seed = {},
                                std::size_t cache_capacity = 4096);
    // Callback runs on the calling thread in shot order; do not reenter this sampler.
    SampleResult sample(Integer shots, const std::function<void(const Integer&,const Integer&)>& on_shot = {});
private:
    Distribution distribution_;
    std::shared_ptr<const ChainPhasePlan> chain_;
    bool chain_checked_=false;
    std::pair<Integer,Integer> bounds_;
    std::size_t cache_capacity_;
    struct Branch {Real probability;bool deterministic;std::shared_ptr<LazyProductBranch> lazy={};};
    struct CachedBranch {std::shared_future<Branch> future;std::list<std::pair<Integer,Integer>>::iterator age;};
    std::map<std::pair<Integer,Integer>,CachedBranch> cache_;
    std::list<std::pair<Integer,Integer>> cache_order_;
    std::mutex cache_mutex_;
    boost::random::mt19937 random_;
    bool indexed_rng_;
    std::mutex mutex_;
    optimization::ForcedShot deterministic_;
    static Real uniform(ShotRandom& random);
    Branch left_probability(const Integer& lower, const Integer& upper, Integer& queries);
};
} // namespace carrier
