#include "../../src/representation/deferred/middle/exact-integer-fwht-convolution/strategy.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool value,std::source_location where=std::source_location::current()) {
    if(!value)throw std::runtime_error("integer FWHT check at line "+std::to_string(where.line()));
}
int main(){try {
    for(bool direct:{true,false,true}) {
    const auto on=Policy{}.with("0024",direct).with("0003",true),off=on.with("0003",false);
    std::vector<Integer> scope;for(unsigned i=0;i<96;++i)scope.push_back((Integer(1)<<110)+i);
    const std::vector<std::size_t> active{0,20,50,65,80,95};
    std::map<Integer,Number> left,right,expected;
    for(unsigned i=0;i<64;++i) {
        Integer key=0;for(unsigned j=0;j<active.size();++j)if((i>>j)&1)key|=Integer(1)<<active[j];
        left.emplace(key,Number(Integer((Integer(1)<<130)+i)*(i%2?-1:1)));
        right.emplace(key,Number(Integer(int(i%7)-3)));
    }
    for(const auto& [a,x]:left)for(const auto& [b,y]:right)expected[a^b]=expected[a^b]+x*y;
    std::erase_if(expected,[](const auto& entry){return entry.second.is_zero();});
    EmbeddedCoefficients a,b;for(const auto& [key,value]:left)a.emplace_back(key,&value);for(const auto& [key,value]:right)b.emplace_back(key,&value);
    const IntegerConvolutionRequest request{a,b,active,true};
    const auto accelerated=integer_convolution(request,on);check(bool(accelerated) && *accelerated==expected);
    check(!integer_convolution(request,off));
    check(ExactIntegerTransform{}.semantic()==Semantic::deferred && ExactIntegerTransform{}.engine()==Engine::representation);
    const WalshSpectrum x(scope,left),y(scope,right);
    for(const auto& policy:{on,off}) {
        check(x.multiplied(y,policy).coefficients()==expected);
        const RepresentationPolicy representation{false,false,0,4,policy};
        const auto product=AdaptiveFactor(x).multiplied(AdaptiveFactor(y),representation);
        for(const Integer key:std::vector<Integer>{0,1,Integer(1)<<95,(Integer(1)<<96)-1})check(product.at(key)==x.at(key)*y.at(key));
    }
    check(!integer_convolution({a,b,active,false},on));
    std::vector<std::size_t> too_wide(13);check(!integer_convolution({a,b,too_wide,true},on));
    const EmbeddedCoefficients empty,small{{0,&left.begin()->second}};
    check(!integer_convolution({empty,b,active,true},on));check(!integer_convolution({small,small,active,true},on));
    // Different scopes require embedding before XOR; include real and complex paths.
    for(const Number coefficient:std::vector<Number>{Number(3),Number(Real(0.5)),Number(Complex{Real(0.5),Real(-0.25)})}) {
        const WalshSpectrum u({scope[0],scope[2]},{{0,coefficient},{1,2},{3,-1}}),v({scope[1],scope[2]},{{0,4},{2,coefficient}});
        for(const auto& policy:{on,off}) {
            const auto product=u.multiplied(v,policy);
            for(unsigned key=0;key<8;++key)check(product.at(key)==u.at((key&1)|((key>>1)&2))*v.at((key>>1)&3));
        }
    }
    }
    std::cout<<"integer FWHT: transformed/reference coefficients, huge integers and masks, policy propagation, eligibility and mixed types passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
