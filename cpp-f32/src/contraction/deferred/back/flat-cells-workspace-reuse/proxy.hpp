#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <memory>
namespace carrier::optimization {
// Stack-owned lease: one reusable workspace per type/thread. Nested calls
// receive independent storage while the outer lease is active.
template<class Workspace>
class WorkspaceLease final : public StageAction<Semantic::deferred,Engine::contraction> {
    struct Cache {Workspace value;bool busy=false;};
    static Cache& cache(){thread_local Cache instance;return instance;}
    Cache* borrowed_=nullptr;
    std::unique_ptr<Workspace> local_;
public:
    explicit WorkspaceLease(const Policy& policy):WorkspaceLease(policy.enabled("0010")){}
    explicit WorkspaceLease(bool reuse) {
        if(reuse && !cache().busy) {borrowed_=&cache();borrowed_->busy=true;}
        else local_=std::make_unique<Workspace>();
    }
    WorkspaceLease(const WorkspaceLease&)=delete;
    WorkspaceLease& operator=(const WorkspaceLease&)=delete;
    ~WorkspaceLease(){if(borrowed_)borrowed_->busy=false;}
    Workspace& get(){return borrowed_?borrowed_->value:*local_;}
};
}
