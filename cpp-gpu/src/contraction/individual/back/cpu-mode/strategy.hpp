#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <span>
#include <array>
#include <cstdlib>
#include <stdexcept>
namespace carrier::optimization {
struct PhaseModeRequest {
    std::span<const std::array<Complex,4>> matrices;
    std::size_t unique_keys;
    bool distance_weights;
};
using PhaseModeStrategy=Strategy<Semantic::individual,Engine::contraction,PhaseModeRequest,bool>;
class DirectPhaseQueries final : public PhaseModeStrategy {
public:
    bool execute(PhaseModeRequest) const override {return false;}
};
class CostedPhaseQueries final : public PhaseModeStrategy {
public:
    bool execute(PhaseModeRequest request) const override {
        std::size_t full_work=0;
        for(std::size_t q=0;q<request.matrices.size();++q) {
            const auto& m=request.matrices[q];
            const bool rx=m[0]==m[3] && m[1]==m[2] && m[0].imag==0 && m[1].real==0;
            if(q<10 || sizeof(Complex)>8) full_work+=rx?6:14;
            else full_work+=request.matrices.size()<=20?(rx?32:48):(rx?64:96);
        }
        const std::size_t point_work=!request.distance_weights?20:(sizeof(Complex)==8?10:6);
        return request.unique_keys>1 && request.unique_keys*point_work>=full_work;
    }
};
inline bool full_phase_transform(PhaseModeRequest request,const Policy& policy) {
    // OFF must select the reference even if a process-wide legacy variable
    // requests full transformation. Explicit ON enables the cost model itself.
    if(policy.choice("0119")==Policy::Choice::off) return DirectPhaseQueries{}.execute(request);
    if(policy.choice("0119")==Policy::Choice::inherit) if(const char* setting=std::getenv("CARRIER_PHASE_CPU_MODE")) {
        const std::string_view mode(setting);
        if(mode=="full") return true;
        if(mode=="points") return false;
        if(mode!="auto") throw std::invalid_argument("CARRIER_PHASE_CPU_MODE must be auto, points or full");
    }
    return CostedPhaseQueries{}.execute(request);
}
}
