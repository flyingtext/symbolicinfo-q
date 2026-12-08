#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <algorithm>
namespace carrier::optimization {
inline bool identical_rx(std::span<const std::array<Complex,4>> matrices){
    if(matrices.empty())return false;
    const auto& m=matrices.front();
    return m[0]==m[3] && m[1]==m[2] && m[0].imag==0 && m[1].real==0 &&
        std::all_of(matrices.begin(),matrices.end(),[&](const auto& x){return x==m;});
}
struct CooperativeRequest {bool fused;unsigned axes;std::span<const std::array<Complex,4>> matrices;};
using CooperativeStrategy=Strategy<Semantic::individual,Engine::contraction,CooperativeRequest,bool>;
class CooperativeGather final:public CooperativeStrategy {public:bool execute(CooperativeRequest r) const override{return r.fused && r.axes>=8 && identical_rx(r.matrices);}};
class SerialGather final:public CooperativeStrategy {public:bool execute(CooperativeRequest) const override{return false;}};
inline const CooperativeStrategy& phase_cooperative(const Policy& p,bool inherited=true){static const CooperativeGather cooperative;static const SerialGather serial;return p.enabled("0130",inherited)?static_cast<const CooperativeStrategy&>(cooperative):serial;}
inline void append_cooperative_weights(std::vector<Complex>& local,const std::array<Complex,4>& m,unsigned axes){
    auto mul=[](Complex a,Complex b){return Complex{a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};};
    std::vector<Complex> diagonal(axes+1,Complex{1,0}),off=diagonal;
    for(unsigned i=1;i<=axes;++i){diagonal[i]=mul(diagonal[i-1],m[0]);off[i]=mul(off[i-1],m[1]);}
    for(unsigned i=0;i<=axes;++i)local.push_back(mul(diagonal[axes-i],off[i]));
}
}
