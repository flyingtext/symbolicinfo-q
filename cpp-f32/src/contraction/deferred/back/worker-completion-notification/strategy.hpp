#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <exception>
#include <mutex>
namespace carrier::optimization {
class CompletionNotification final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool final_only_;
public:
 explicit CompletionNotification(const Policy& policy):final_only_(policy.enabled("0053")){}
 template<class Notification>
 void finish(std::size_t& remaining,std::size_t completed,std::exception_ptr& error,const std::exception_ptr& failure,std::mutex& mutex,Notification& done)const{
  bool finished;
  {
   std::lock_guard lock(mutex);
   if(failure && !error)error=failure;
   remaining-=completed;finished=remaining==0;
  }
  if(finished || !final_only_)done.notify_all();
 }
};
}
