#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <mutex>
namespace carrier::optimization {
class WorkspaceLocks final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool split_;
public:
 explicit WorkspaceLocks(const Policy& policy):split_(policy.enabled("0054")){}
 std::unique_lock<std::mutex> scalar(std::mutex* mutex)const{return mutex?std::unique_lock<std::mutex>(*mutex):std::unique_lock<std::mutex>{};}
 std::unique_lock<std::mutex> batch(std::mutex* scalar_mutex,std::mutex* batch_mutex)const{return scalar(split_?batch_mutex:scalar_mutex);}
 void release_captured(std::unique_lock<std::mutex>& lock)const{if(split_ && lock.owns_lock())lock.unlock();}
};
}
