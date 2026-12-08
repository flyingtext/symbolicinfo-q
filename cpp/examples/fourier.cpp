#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <iostream>
int main() {
    using namespace carrier;
    Factor repeated{{0,1,2,3,4,5},{}};
    for(Integer x=0;x<64;++x) repeated.entries.emplace(x,Number((x&1)!=0?2:1));
    auto spectrum=AdaptiveFactor(repeated).optimized({true,true,8192,4});
    Factor threshold{{0,1,2,3,4,5,6,7},{}};
    for(Integer x=0;x<127;++x) threshold.entries.emplace(x,1);
    auto diagram=AdaptiveFactor(threshold).optimized();
    std::cout<<"repeated table: 64 entries -> "<<spectrum.units()<<" Walsh coefficients\n";
    std::cout<<"threshold table: 127 entries -> "<<diagram.units()<<" DD nodes\n";
    auto s=Carrier::quantum(16).session();
    s.walsh_transform(65535).fourier_evolve(Real("0.2"),{{3,Real("0.7")},{12,Real("-0.4")}})
        .gate("cx",{0,4}).parity_phase(17,Real("0.3")).walsh_transform(65535);
    auto state=s.compile();
    auto job=FactorContraction(FactorGraph::born(state.circuit(),{Predicate::subcube(17,1)}));
    while(!job.complete()) job=job.advance(8);
    std::cout<<"16-qubit partial mass = "<<job.result().str()<<'\n';
    std::cout<<"Walsh steps = "<<job.walsh_steps()<<"; DD steps = "<<job.dd_steps()<<'\n';
}
