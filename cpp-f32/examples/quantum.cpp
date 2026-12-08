#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <iostream>
int main() {
    using namespace carrier;
    auto source=Carrier::quantum(2);
    auto s=source.session();
    s.evolve(4).gate("h",{0}).gate("cx",{0,1}).observe(Predicate::subcube(3,3));
    auto bell=s.compile();
    auto d=bell.distribution();
    std::cout<<"P(00) = "<<d.marginal(3,0)<<"; P(11) = "<<d.marginal(3,3)<<'\n';
    std::cout<<"P(q1=1 | q0=1) = "<<d.conditioned(Predicate::subcube(1,1)).marginal(2,2)<<'\n';
    s.filter(Predicate::subcube(1,1)).gate("x",{1});
    auto filtered=s.compile().distribution();
    std::cout<<"projection mass = "<<filtered.total_mass()<<"; P(01) = "<<filtered.marginal(3,1)<<'\n';
    auto job=FactorContraction(FactorGraph::born(bell.circuit(),{Predicate::subcube(3,3)}));
    while(!job.complete()) job=job.advance(1);
    std::cout<<"sliced Born mass = "<<job.result().str()<<'\n';
}
