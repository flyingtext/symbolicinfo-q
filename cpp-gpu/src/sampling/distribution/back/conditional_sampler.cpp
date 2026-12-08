#include "sampling/individual/back/gpu-histogram/strategy.hpp"
#include "carrier/sampling/distribution/back/sampling-table/strategy.hpp"
#include "carrier/sampling/distribution/back/sampling-table-policy/strategy.hpp"
#include "carrier/sampling/distribution/back/prefix-request-batch/proxy.hpp"
#include "carrier/sampling/distribution/back/callback-free-shot-batch/strategy.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include <boost/random/seed_seq.hpp>
#include <random>
#include <array>
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
#include "carrier/common/execution/parallel.hpp"

namespace carrier {
ConditionalSampler::ConditionalSampler(Distribution distribution, std::optional<Integer> seed,
                                       std::size_t cache_capacity)
    : distribution_(std::move(distribution)), bounds_(distribution_.key_bounds()), cache_capacity_(cache_capacity),indexed_rng_(ShotRandom::indexed_mode(distribution_.optimizations())),deterministic_(distribution_.optimizations()) {
    std::vector<boost::random::mt19937::result_type> words;
    if (seed) {
        if (*seed < 0) throw std::invalid_argument("negative sampling seed");
        do {
            words.push_back((*seed & Integer("4294967295")).convert_to<boost::random::mt19937::result_type>());
            *seed >>= 32;
        } while (*seed != 0);
    } else {
        std::random_device entropy;
        for (std::size_t i=0; i<10; ++i) words.push_back(entropy());
    }
    boost::random::seed_seq sequence(words.begin(),words.end());
    random_.seed(sequence);
}
Real ConditionalSampler::uniform(ShotRandom& random) {
    // Exactly representable 24-bit grid in [0,1); never rounds up to one.
    return static_cast<Real>(random() >> 8) * 0x1p-24f;
}
ConditionalSampler::Branch ConditionalSampler::left_probability(const Integer& lower, const Integer& upper, Integer& queries) {
    auto key=std::make_pair(lower,upper);
    std::shared_future<Branch> future;
    std::shared_ptr<std::promise<Branch>> promise;
    {
        std::lock_guard lock(cache_mutex_);
        if (const auto found=cache_.find(key); found!=cache_.end()) {future=found->second.future; cache_order_.splice(cache_order_.end(),cache_order_,found->second.age); }
        else if(cache_capacity_) {
            if(cache_.size()>=cache_capacity_ && !cache_order_.empty()) {
                auto oldest=cache_.find(cache_order_.front());
                if(oldest!=cache_.end() && oldest->second.future.wait_for(std::chrono::seconds(0))==std::future_status::ready) {
                    cache_.erase(oldest);cache_order_.pop_front();
                }
            }
            if(cache_.size()<cache_capacity_) {
                promise=std::make_shared<std::promise<Branch>>();future=promise->get_future().share();
                cache_order_.push_back(key);
                try {cache_.emplace(key,CachedBranch{future,std::prev(cache_order_.end())});}catch(...){cache_order_.pop_back();throw;}
            }
        }
    }
    if (future.valid() && !promise) return future.get();
    try {
        if(auto table=distribution_.sampling_table()) {
            const Integer size=upper-lower;
            const auto bit=boost::multiprecision::msb(size)-1;
            const auto value=table->branch(bit,lower);++queries;
            Branch branch{value.probability,value.deterministic};
            if(promise) promise->set_value(branch);
            return branch;
        }
        if(auto lazy=distribution_.lazy_split(lower,upper)) {
            ++queries;Branch branch{0,false,std::move(lazy)};
            if(promise) promise->set_value(branch);
            return branch;
        }
        const auto masses=distribution_.sampling_split(lower,upper);
        ++queries;
        const auto& left=masses[0]; const auto& right=masses[1];
        if (left<0 || right<0 || left+right<=0) throw std::domain_error("invalid conditional sampling mass");
        Branch branch{Real(left/(left+right)),left==0 || right==0};
        if (promise) promise->set_value(branch);
        return branch;
    } catch (...) {
        if (promise) promise->set_exception(std::current_exception());
        throw;
    }
}
SampleResult ConditionalSampler::sample(Integer shots,const std::function<void(const Integer&,const Integer&)>& on_shot) {
    if (shots<0) throw std::invalid_argument("negative shot count");
    std::lock_guard lock(mutex_);
    SampleResult result; result.shots=shots;
    if(shots>0 && !chain_checked_) {chain_=distribution_.chain_sampling_plan();chain_checked_=true;}
    if(chain_ && !(indexed_rng_ && !on_shot && std::getenv("CARRIER_GPU_HISTOGRAM") && std::string_view(std::getenv("CARRIER_GPU_HISTOGRAM"))=="1")) {
        const auto workers=chain_->parallelism();
        auto prefixes=shots>Integer(workers)?chain_->prefix_cache(workers):nullptr;
        Integer completed=0;
        std::vector<optimization::ShotSeed> seeds;ShotRandomBatch randoms;
        while(completed<shots) {
            const Integer remaining=shots-completed;
            const auto gpu_count=completed==0 && on_shot?std::size_t(0):chain_->gpu_batch_capacity(remaining<Integer(32768)?detail::index(remaining):32768);
            const auto capacity=completed==0 && on_shot?std::size_t(1):(gpu_count?gpu_count:workers);
            const auto count=remaining<Integer(capacity)?detail::index(remaining):capacity;
            seeds.resize(count);
            for(auto& seed:seeds)for(auto& word:seed)word=random_();
            auto gpu_keys=gpu_count?chain_->sample_gpu(seeds,indexed_rng_):std::nullopt;
            std::vector<Integer> keys;
            if(gpu_keys)keys=std::move(*gpu_keys);
            else {
                randoms.reset(seeds,indexed_rng_);
                keys=chain_->sample_batch(count,[&](std::size_t i,std::size_t,const Real& p) {
                    return p!=1 && (p==0 || randoms.uniform(i)>=p);
                },prefixes.get());
            }
            for(const auto& key:keys) {++result.counts[key];++completed;if(on_shot)on_shot(completed,key);}
        }
        return result;
    }
    Integer completed=0;
    const bool histogram_mode=indexed_rng_&&!on_shot&&std::getenv("CARRIER_GPU_HISTOGRAM")&&std::string_view(std::getenv("CARRIER_GPU_HISTOGRAM"))=="1";
    if(histogram_mode && shots>0 && bounds_.second-bounds_.first>1 && !distribution_.sampling_table())
        (void)left_probability(bounds_.first,bounds_.second,result.probability_queries);

    std::vector<optimization::ShotSeed> seeds;
    std::vector<Integer> keys,queries;
    std::vector<unsigned char> deterministic;
    while (completed<shots) {
        // First result is published promptly; subsequent bounded waves run in parallel.
        const Integer remaining=shots-completed;
        if(deterministic_.aggregate(result,remaining,bool(on_shot))) {
            completed=shots;break;
        }
        auto table=distribution_.sampling_table();
        if(table && !optimization::sampling_table_policy(distribution_.optimizations()).execute({table->qubits(),remaining,bool(on_shot)})) table.reset();
        const auto capacity=optimization::shot_batch(distribution_.optimizations()).execute({Parallel::concurrency(),completed==0,bool(on_shot),bool(table)});
        const auto count=remaining<Integer(capacity)?detail::index(remaining):capacity;
        seeds.resize(count);
        for (auto& seed:seeds) for (auto& word:seed) word=random_();
        keys.assign(count,Integer(0));queries.assign(count,Integer(0));
        deterministic.assign(count,1);
        bool gpu_sampled=false;
        if(table && !deterministic_ && (completed!=0 || !on_shot) && table->qubits()<=65536 &&
           count*table->qubits()<=4194304 && ComputeExecutor::selected()!=ComputeBackend::cpu &&
           (is_gpu_backend(ComputeExecutor::selected()) || (count>=256 && count*table->qubits()>=262144))) {
            const auto view=table->gpu_view();
            std::vector<Real> random_values;
            std::vector<std::uint32_t> shot_seeds;
            if(indexed_rng_) {
                shot_seeds.reserve(4*count);
                for(const auto& seed:seeds)for(auto word:seed)shot_seeds.push_back(std::uint32_t(word));
            } else {
                random_values.resize(count*table->qubits());
                Parallel::for_each(count,1,[&](std::size_t i) {
                    ShotRandom random(seeds[i],false);
                    for(std::size_t k=0;k<table->qubits();++k)random_values[i*table->qubits()+k]=uniform(random);
                },distribution_.optimizations());
            }
            if(auto words=ComputeExecutor::sample_table(table->qubits(),view.topology,view.probabilities,random_values,count,false,{},histogram_mode,distribution_.optimizations(),shot_seeds)) {
                if(histogram_mode) {
                    optimization::GpuHistogram::merge(*words,table->qubits(),result.counts);
                    completed+=count;continue;
                }
                const auto width=(table->qubits()+31)/32;
                for(std::size_t i=0;i<count;++i) {
                    import_bits(keys[i],words->begin()+i*(width+1),words->begin()+i*(width+1)+width,32,false);
                    deterministic[i]=(*words)[i*(width+1)+width]==0;
                }
                gpu_sampled=true;
            }
        }
        if(gpu_sampled) {
            // Publish through the common callback path, after the executor lock is released.
        } else if(table && !deterministic_) {
            optimization::table_lanes(distribution_.optimizations()).execute({*table,seeds,keys,deterministic,indexed_rng_,&ConditionalSampler::uniform,distribution_.optimizations()});
        } else Parallel::for_each(count,1,[&](std::size_t i) {
            if(deterministic_) {keys[i]=*deterministic_;return;}
            ShotRandom random(seeds[i],indexed_rng_);
            auto [lower,upper]=bounds_;
            std::shared_ptr<LazyProductBranch> lazy_child;
            while (upper-lower>1) {
                const Integer middle=lower+(upper-lower)/2;
                if(!lazy_child)if(auto high=distribution_.bounded_choice(lower,upper,[&]{return uniform(random);})) {
                    ++queries[i];deterministic[i]=0;
                    if(*high)lower=middle;else upper=middle;
                    continue;
                }
                const auto branch=lazy_child?Branch{0,false,lazy_child}:left_probability(lower,upper,queries[i]);
                if(branch.lazy) {
                    const auto choice=branch.lazy->choose([&]{return uniform(random);});
                    if(!choice.deterministic) deterministic[i]=0;
                    bool created=false;
                    lazy_child=branch.lazy->child(choice.high,&created);
                    if(created) ++queries[i];
                    if(choice.high) lower=middle;else upper=middle;
                    continue;
                }
                const auto& p=branch.probability;
                if(!branch.deterministic) deterministic[i]=0;
                if (p==1 || (p!=0 && uniform(random)<p)) upper=middle;
                else lower=middle;
            }
            keys[i]=std::move(lower);
        },distribution_.optimizations());
        for (std::size_t i=0;i<count;++i) {
            if(deterministic[i]) deterministic_.remember(keys[i]);
            ++result.counts[keys[i]];
            result.probability_queries+=queries[i];
            ++completed;
            if (on_shot) on_shot(completed,keys[i]);
        }
    }
    return result;
}
} // namespace carrier
