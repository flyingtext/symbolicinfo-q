#include <bit>
#include "../../src/representation/deferred/middle/walsh-float/strategy.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <cmath>
#include <iostream>
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool value,std::source_location where=std::source_location::current()) {
    if(!value)throw std::runtime_error("float Walsh check at line "+std::to_string(where.line()));
}
void near(const Number& a,const Number& b) {
    const auto x=a.complex(),y=b.complex();
    check(std::abs(x.real-y.real)+std::abs(x.imag-y.imag)<=Real(0.0002)*(Real(1)+std::abs(y.real)+std::abs(y.imag)));
}
Number direct(const std::vector<Number>& values,unsigned mask) {
    Number result;for(unsigned key=0;key<values.size();++key)result=result+((std::popcount(key&mask)&1)?-values[key]:values[key]);return result;
}
int main(){try {
    const auto on=Policy{}.with("0163",true),off=on.with("0163",false);
    for(bool notifications:{false,true}) for(const auto& policy:{on.with("0053",notifications),off.with("0053",notifications)}) {
        const auto& transform=walsh_butterfly(policy);
        check(transform.semantic()==Semantic::deferred && transform.engine()==Engine::representation);
        for(unsigned count:{0,1,8,128,256})for(bool complex:{false,true}) {
            std::vector<Number> values;for(unsigned i=0;i<count;++i) {
                const Real real=Real(int(i%17)-8)/Real(13),imag=Real(int(i%11)-5)/Real(7);
                values.push_back(complex?Number(Complex{real,imag}):Number(real));
            }
            const auto source=values;transform.execute(values);
            for(unsigned i=0;i<count;++i)near(values[i],direct(source,i));
            transform.execute(values);for(unsigned i=0;i<count;++i)near(values[i]/Number(count),source[i]);
        }
        std::vector<Number> exact(128);exact[0]=Number(Integer(1)<<160);exact[7]=Number(-3);
        const auto source=exact;transform.execute(exact);for(unsigned i=0;i<128;++i)check(exact[i]==direct(source,i));
        bool rejected=false;std::vector<Number> invalid(3);try{transform.execute(invalid);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
    }
    Factor raw;for(unsigned i=0;i<7;++i)raw.variables.push_back((Integer(1)<<90)+i);
    for(unsigned i=0;i<128;++i)raw.entries.emplace(i,Number(Complex{Real(int(i%13)-6)/Real(16),Real(int(i%7)-3)/Real(32)}));
    std::map<Integer,Number> coefficients;
    for(unsigned i=0;i<128;++i)coefficients.emplace(i,Number(Complex{Real(int(i%11)-5)/Real(64),Real(int(i%5)-2)/Real(128)}));
    const WalshSpectrum dense(raw.variables,coefficients);
    for(bool notifications:{false,true}) for(const auto& policy:{on.with("0053",notifications),off.with("0053",notifications)}) {
        const auto spectrum=WalshSpectrum::from_sparse(raw,1024,policy);
        const auto restored=spectrum.sparse(20000,policy);
        for(unsigned i=0;i<128;++i)near(AdaptiveFactor(restored).at(i),raw.entries.at(i));
        const auto values=dense.sparse(1024,policy);
        for(unsigned i=0;i<128;++i)near(AdaptiveFactor(values).at(i),dense.at(i));
        for(bool integer_transform:{false,true}) {
            const auto mixed=policy.with("0003",integer_transform);
            const auto product=dense.multiplied(dense,mixed);
            const auto adaptive=AdaptiveFactor(dense).multiplied(AdaptiveFactor(dense),RepresentationPolicy{false,false,0,4,mixed});
            for(unsigned i=0;i<128;++i){near(product.at(i),dense.at(i)*dense.at(i));near(adaptive.at(i),product.at(i));}
        }
        bool exhausted=false;try{WalshSpectrum::from_sparse(raw,1023,policy);}catch(const ConversionLimit&){exhausted=true;}check(exhausted);
    }
    std::cout<<"float Walsh: packed/sequential dispatch, direct oracle, inverse, exact integer fallback, three conversion paths and policy combinations passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
