#include "../../src/representation/deferred/middle/refine-split/command.hpp"
#include "../../src/contraction/deferred/middle/refine-loop/command.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool value,std::source_location where=std::source_location::current()){if(!value)throw std::runtime_error("refinement module check at line "+std::to_string(where.line()));}
Number sum(const std::vector<AdaptiveFactor>& factors,const std::map<Integer,bool>& fixed={}) {
    std::set<Integer> variables;for(const auto& f:factors)variables.insert(f.variables().begin(),f.variables().end());
    for(const auto& [v,bit]:fixed){(void)bit;variables.insert(v);}
    std::vector<Integer> axes(variables.begin(),variables.end());check(axes.size()<10);
    Number total=0;
    for(unsigned assignment=0;assignment<(1u<<axes.size());++assignment) {
        auto bit=[&](const Integer& v){return bool((assignment>>(std::lower_bound(axes.begin(),axes.end(),v)-axes.begin()))&1);};
        bool valid=true;for(const auto& [v,required]:fixed)valid &= bit(v)==required;if(!valid)continue;
        Number value=1;
        for(const auto& factor:factors){Integer local=0;for(unsigned p=0;p<factor.variables().size();++p)if(bit(factor.variables()[p]))local|=Integer(1)<<p;value=value*factor.at(local);}
        total=total+value;
    }
    return total;
}
int main(){try {
    const Integer a=(Integer(1)<<100)+1,b=a+1;
    const Factor separable{{a,b},{{0,2},{1,4},{2,3},{3,6}}};
    const AdaptiveFactor input(separable);
    for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool split:{false,true})for(bool refine:{false,true}) {
        RepresentationPolicy policy;policy.optimizations=optimization::Policy{}.with("0024",direct).with("0028",identities).with("0107",split).with("0108",refine);
        const auto parts=input.decomposed(policy);
        check(parts.size()==(split?2:1));check(sum(parts)==Number(15));
        const auto result=ContractionPlan::refine({input},{},policy);
        check(sum(result)==Number(15));
        if(!refine)check(result.size()==1 && result.front().variables()==input.variables());
        else check(std::all_of(result.begin(),result.end(),[](const auto& f){return f.variables().empty();}));
        const auto pinned=ContractionPlan::refine({input},{b},policy);
        check(sum(pinned,{{b,false}})==Number(6));check(sum(pinned,{{b,true}})==Number(9));
        FactorContraction contraction(FactorGraph::from_factors({separable}),policy);
        check(contraction.contracted().result()==Number(15));
        // Iterating after no-op results must not lose factors or loop forever.
        check(sum(ContractionPlan::refine(result,{},policy))==Number(15));
        for(const auto& raw:std::vector<Factor>{
            {{a,b},{{0,2},{1,4},{2,3},{3,7}}},
            {{a,b},{}},
            {{a,b},{},std::map<Integer,Number>{{0,2},{1,4},{2,3},{3,6}}},
            {{a,b},{{0,Number(Complex{1,1})},{1,Number(Complex{2,2})},{2,Number(Complex{3,3})},{3,Number(Complex{6,6})}}}
        }) {
            AdaptiveFactor factor(raw);const auto expected=sum({factor});
            check(sum(factor.decomposed(policy))==expected);
            check(sum(ContractionPlan::refine({factor},{},policy))==expected);
            if(!split)check(factor.decomposed(policy).size()==1);
        }
    }
    std::cout<<"refinement modules: split/reference structure, four policies, exact sums, retained axes and repeat contraction passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
