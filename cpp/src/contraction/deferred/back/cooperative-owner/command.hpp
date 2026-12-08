#pragma once
#include "contraction/deferred/back/parallel-work-granularity/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>
namespace carrier::optimization {
class CooperativeOwner final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 template<class Group,class PoolFactory> void execute(PoolFactory get_pool,bool worker,std::size_t count,std::size_t grain,
   const std::function<void(std::size_t)>& operation,bool caller_helps,const Policy& policy) const {
    if(caller_helps && !policy.enabled("0168")){for(std::size_t i=0;i<count;++i)operation(i);return;}
    const WorkGranularity scheduling(policy);
    grain=WorkGranularity::grain(grain);
    if(scheduling.inline_work(count,grain)){for(std::size_t i=0;i<count;++i)operation(i);return;}
    auto& pool=get_pool();
    if (pool.size==1) {
        for (std::size_t i=0;i<count;++i) operation(i);
        return;
    }
    const auto busy=pool.active.load();
    if (WorkGranularity::saturated(worker,busy,pool.size)) {
        // All CPUs already execute outer work. Avoid queueing redundant nested helpers.
        for (std::size_t i=0;i<count;++i) operation(i);
        return;
    }
    auto group=std::make_shared<Group>(count,grain,operation,policy);
    pool.submit(group,WorkGranularity::helpers(worker,caller_helps,pool.size,busy,count,grain));
    // A nested worker helps only its own group, never an unrelated task that
    // might wait on an ancestor (e.g. a shared sampling-prefix future).
    if (worker || caller_helps) group->run();
    std::unique_lock lock(group->mutex);
    group->done.wait(lock,[&]{return group->remaining==0;});
    if (group->error) std::rethrow_exception(group->error);
 }
};
}
