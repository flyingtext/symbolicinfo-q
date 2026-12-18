#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <source_location>
using namespace carrier;

static void check(bool ok,std::source_location where=std::source_location::current()) {
    if(!ok) throw std::runtime_error("scalar product regression at line "+std::to_string(where.line()));
}

int main() {
    // Intermediate magnitudes 2^+/-240 are outside binary32.
    for(int sign:{-1,1}) {
        std::vector<Factor> factors;
        for(int direction:{sign,-sign}) for(int i=0;i<240;++i)
            factors.push_back(Factor{{},{{0,Number(Real(direction>0?2:0.5))}}});
        factors.insert(factors.begin()+240,Factor{{},{{0,Number(Complex{0,1})}}});
        auto graph=FactorGraph::from_factors(factors,{});
        const auto expected=Number(Complex{0,1});
        check(FactorContraction(graph).result()==expected);
        check(FactorContraction::prepare_queries(graph).result()==expected);
    }
    // A scalar smaller than denorm_min must survive the frontier until
    // independent output factors restore the absolute weight.
    {
        std::vector<Factor> factors(180,Factor{{},{{0,Real(0.5)}}});
        const Number large=std::scalbn(Real(1),89);
        for(int i=0;i<2;++i) factors.push_back(Factor{{i},{{0,large},{1,large}}});
        const auto graph=FactorGraph::from_factors(factors,{0,1});
        const auto frontier=FactorContraction::prepare_queries(graph);
        const auto& roots=frontier.factors();
        check(frontier.product_mass({0,1},0,0)==Number(1));
        check(ConditionalPlanCache(roots,{0,1}).mass(0,0)==Number(1));
        const auto decision=DecisionMassPlan::compile(roots,{0,1});
        check(decision && decision->mass(0,0)==Number(1));
        const auto weights=ConditionalPlanCache(roots,{0,1},true).conditional_split(0,0,0);
        check(!weights[0].is_zero() && weights[0]==weights[1]);
        factors.push_back(Factor{{},{}});
        check(FactorContraction::prepare_queries(FactorGraph::from_factors(factors,{0,1})).contracted().result().is_zero());
    }
    bool rejected=false;
    try {
        (void)ContractionEngine{}.distribution(QuantumCircuit(1),{Predicate::subcube(1,1)});
    } catch(const std::domain_error& error) {
        rejected=std::string_view(error.what())=="distribution has zero mass";
    }
    check(rejected);
}
