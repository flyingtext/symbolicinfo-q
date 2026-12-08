#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <functional>
#include <cstddef>
namespace carrier::optimization {
struct PhaseFenceRequest {bool final_layer;const std::function<void()>& wait;};
using PhaseFenceCommand=Strategy<Semantic::individual,Engine::contraction,PhaseFenceRequest,void>;
class ReadbackCompletion final:public PhaseFenceCommand {public:void execute(PhaseFenceRequest r) const override{if(!r.final_layer)r.wait();}};
class SubmissionCompletion final:public PhaseFenceCommand {public:void execute(PhaseFenceRequest r) const override{r.wait();}};
inline const PhaseFenceCommand& phase_fence(const Policy& p){static const ReadbackCompletion readback;static const SubmissionCompletion submission;return p.enabled("0117")?static_cast<const PhaseFenceCommand&>(readback):submission;}
// Queue order preserves layer dependencies; throttle pending upload staging.
class PhaseSubmissionWindow {
 bool enabled_;std::size_t limit_,budget_,pending_=0,bytes_=0;
public:
 PhaseSubmissionWindow(bool enabled,std::size_t limit=8,std::size_t budget=8*1024*1024):enabled_(enabled),limit_(limit),budget_(budget){}
 template<class Wait> void before(std::size_t bytes,Wait wait){if(enabled_ && pending_ && (bytes>=budget_ || bytes_>budget_-bytes)){wait();pending_=bytes_=0;}}
 template<class Wait> void submitted(std::size_t bytes,bool last,Wait wait){
  ++pending_;bytes_+=bytes;
  if(!enabled_ || (!last && (pending_>=limit_ || bytes_>=budget_))){wait();pending_=bytes_=0;}
 }
};

}
