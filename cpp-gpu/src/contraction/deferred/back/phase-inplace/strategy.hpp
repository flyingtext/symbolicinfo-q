#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
struct PhaseStoragePlan {
    bool inplace;
    bool needs_spectrum(bool all_quadratic) const{return !inplace && !all_quadratic;}
    unsigned mode(bool quadratic,std::size_t layer) const{return quadratic?(layer?9u:8u):(inplace?10u:(layer?3u:1u));}
    bool binds_state(bool spectrum_step) const{return !(inplace && spectrum_step);}
    bool binds_spectrum(bool quadratic,bool spectrum_step) const{return !quadratic && (!inplace || spectrum_step);}
    template<class Buffers> Buffers& phase_buffers(Buffers& arena,Buffers& spectrum) const{return inplace?arena:spectrum;}
};
using PhaseStorageStrategy=Strategy<Semantic::deferred,Engine::contraction,std::size_t,PhaseStoragePlan>;
class InplacePhaseStorage final:public PhaseStorageStrategy {public:PhaseStoragePlan execute(std::size_t layers) const override{return {layers==1};}};
class SeparatePhaseStorage final:public PhaseStorageStrategy {public:PhaseStoragePlan execute(std::size_t) const override{return {false};}};
inline const PhaseStorageStrategy& phase_storage(const Policy& p){static const InplacePhaseStorage inplace;static const SeparatePhaseStorage separate;return p.enabled("0141")?static_cast<const PhaseStorageStrategy&>(inplace):separate;}
}
