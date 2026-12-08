#include "../../src/contraction/deferred/middle/readonly-partial-contraction/strategy.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include <iostream>
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool value,std::source_location where=std::source_location::current()) {
    if(!value)throw std::runtime_error("partial contraction check at line "+std::to_string(where.line()));
}
template<class F> void rejects(F&& function) {
    bool caught=false;try{function();}catch(const std::invalid_argument&){caught=true;}check(caught);
}
int main(){try {
    const Factor scale_source{{0,1},{{0,2},{1,4},{2,6},{3,8}}};
    const std::vector<AdaptiveFactor> scale_inputs{
        AdaptiveFactor(scale_source),
        AdaptiveFactor(WalshSpectrum(scale_source.variables,scale_source.entries)),
        AdaptiveFactor(DecisionDiagram::from_sparse(scale_source))};
    for(bool direct:{true,false,true})for(bool compressed:{false,true}) {
        const auto policy=Policy{}.with("0024",direct).with("0001",compressed);
        for(const auto& factor:scale_inputs) {
            const auto scaled=factor.rescaled(policy);
            for(unsigned key=0;key<4;++key)
                check(scaled.at(key)==factor.at(key)*Number::decimal("0.0625"));
            for(unsigned mask=0;mask<4;++mask)for(unsigned pattern=0;pattern<4;++pattern)if((pattern&mask)==pattern) {
                Number expected;
                for(unsigned key=0;key<4;++key)if((key&mask)==pattern)
                    expected=expected+factor.at(key)*Number::decimal("0.0625");
                check(scaled.contract(mask,pattern,policy)==expected);
            }
        }
        check(AdaptiveFactor(Factor{{0},{}}).rescaled(policy).zero());
    }
    const Integer a=(Integer(1)<<110),b=a+1,c=a+2;
    const Factor raw{{a,b,c},{{0,Number(Complex{2,1})},{1,3},{3,-2},{4,5},{6,7},{7,Number(Complex{-1,2})}}};
    const std::vector<AdaptiveFactor> inputs{AdaptiveFactor(raw),AdaptiveFactor(WalshSpectrum::from_sparse(raw,4096)),AdaptiveFactor(DecisionDiagram::from_sparse(raw))};
    for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true}) {
        const auto policy=Policy{}.with("0024",direct).with("0028",identities).with("0001",enabled).with("0140",false);
        const RepresentationPolicy representation{.optimizations=policy};
        const auto graph=FactorGraph::from_factors({Factor{{a},{{0,2},{1,3}}},Factor{{b},{{0,5},{1,7}}}},{a,b,c});
        FactorContraction product_graph(graph,representation);
        for(unsigned mask=0;mask<8;++mask)for(unsigned pattern=0;pattern<8;++pattern)if((mask&pattern)==pattern) {
            Number expected=0;
            for(unsigned key=0;key<8;++key)if((key&mask)==pattern)expected=expected+Number((key&1?3:2)*(key&2?7:5));
            const auto mass=product_graph.product_mass({a,b,c},mask,pattern);check(bool(mass));check(*mass==expected);
        }

        check(partial_contraction(policy).semantic()==Semantic::deferred);
        check(partial_contraction(policy).engine()==Engine::contraction);
        check((dynamic_cast<const CompressedPartialContraction*>(&partial_contraction(policy))!=nullptr)==enabled);
        for(const auto& factor:inputs) {
            for(unsigned mask=0;mask<8;++mask)for(unsigned pattern=0;pattern<8;++pattern)if((pattern&mask)==pattern) {
                Number expected;
                for(const auto& [key,value]:raw.entries)if((key&mask)==pattern)expected=expected+value;
                check(factor.contract(mask,pattern,policy)==expected);
            }
            for(unsigned axis=0;axis<3;++axis) {
                const auto variable=raw.variables[axis];const auto sum=factor.summed(variable,representation);
                for(bool value:{false,true}) {
                    const auto fixed=factor.conditioned(variable,value,policy);
                    if(!enabled)check(fixed.backend()==TensorBackend::sparse && sum.backend()==TensorBackend::sparse);
                    else check(fixed.backend()==factor.backend());
                    for(unsigned key=0;key<4;++key) {
                        const unsigned low=(1u<<axis)-1,source=(key&low)|((key>>axis)<<(axis+1));
                        auto lookup=[&](unsigned k){auto it=raw.entries.find(k);return it==raw.entries.end()?Number(0):it->second;};
                        check(fixed.at(key)==lookup(source|(unsigned(value)<<axis)));
                        check(sum.at(key)==lookup(source)+lookup(source|(1u<<axis)));
                    }
                }
            }
            check(factor.conditioned(c+1,false,policy).variables()==factor.variables());
            rejects([&]{factor.summed(c+1,representation);});
            rejects([&]{factor.contract(8,0,policy);});
            rejects([&]{factor.contract(-1,0,policy);});
            rejects([&]{factor.contract(1,2,policy);});
        }
        // A constant DD omits every axis; free assignments must still contribute.
        Factor constant{{a,b,c},{}};for(unsigned key=0;key<8;++key)constant.entries.emplace(key,3);
        const AdaptiveFactor compressed(DecisionDiagram::from_sparse(constant));check(compressed.units()==1);
        check(compressed.contract(0,0,policy)==Number(24));check(compressed.contract(1,1,policy)==Number(12));
        check(compressed.summed(b,representation).at(0)==Number(6));
        const auto mass=DecisionMassPlan::compile({compressed},{a,b,c},16384,policy);check(bool(mass));
        check(mass->mass(0,0)==Number(24));check(mass->mass(1,1)==Number(12));
        const auto split=mass->conditional_split(0,0,1);check(split[0]==split[1] && !split[0].is_zero());
        const AdaptiveFactor zero(Factor{{a,b},{}});check(zero.contract(0,0,policy).is_zero());
        check(zero.conditioned(a,true,policy).zero());
        const AdaptiveFactor scalar(Factor{{},{{0,7}}});check(scalar.contract(0,0,policy)==Number(7));
    }
    std::cout<<"partial contraction: independent values, three representations, dispatch, absent axes, constant DD multiplicity, wide labels and mass plan passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
