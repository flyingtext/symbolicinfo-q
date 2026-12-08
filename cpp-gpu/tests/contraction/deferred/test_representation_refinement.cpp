#include "../../test_support.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <iostream>
using namespace carrier;
Number product(const std::vector<AdaptiveFactor>& fs,const Integer& key) {
    Number value=1;
    for(const auto& f:fs) {
        Integer local=0;
        for(std::size_t i=0;i<f.variables().size();++i)
            if(boost::multiprecision::bit_test(key,f.variables()[i].convert_to<unsigned>())) local|=Integer(1)<<i;
        value=value*f.at(local);
    }
    return value;
}
void representations() {
    Factor raw{{0,1,2},{{0,2},{1,-2},{2,3},{3,-3},{4,5},{5,-5},{6,7},{7,-7}}};
    std::vector<AdaptiveFactor> forms{AdaptiveFactor(raw),
        AdaptiveFactor(WalshSpectrum::from_sparse(raw,4096)),
        AdaptiveFactor(DecisionDiagram::from_sparse(raw))};
    for(const auto& f:forms) {
        auto parts=f.decomposed();CHECK(parts.size()>1);
        for(Integer key=0;key<8;++key) CHECK(product(parts,key)==f.at(key));
        RepresentationPolicy disabled;disabled.trial_work=0;
        CHECK(f.decomposed(disabled).size()==1);
    }
    AdaptiveFactor proportional(Factor{{0,1},{{0,2},{1,3},{2,6},{3,9}}});
    auto proportional_parts=proportional.decomposed();CHECK(proportional_parts.size()==2);
    for(Integer key=0;key<4;++key) CHECK(product(proportional_parts,key)==proportional.at(key));
    // Neither two-axis block is itself separable: this needs a block partition.
    Factor grouped{{0,1,2,3},{}};
    const int a[]={1,2,3,5},b[]={1,7,11,13};
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)grouped.entries.emplace(Integer(i+4*j),Number(a[i]*b[j]));
    auto groups=AdaptiveFactor(grouped).decomposed();CHECK(groups.size()==2);
    for(Integer key=0;key<16;++key) CHECK(product(groups,key)==AdaptiveFactor(grouped).at(key));
    // Optional rank trials must decline an overflowing ratio/product.
    AdaptiveFactor extremes(Factor{{0,1},{{0,1},{1,Number::decimal("1e10")},
        {2,Number::decimal("1e30")},{3,Number::decimal("1e30")}}});
    CHECK(extremes.decomposed({false,false,4096,4}).size()==1);
    // A nearly separable table must not be split with a floating tolerance.
    Factor near{{0,1},{{0,1},{1,1},{2,2},{3,Number::decimal("2.0001")}}};
    CHECK(AdaptiveFactor(near).decomposed().size()==1);
    // Wide two-term parity remains compressed: no dense conversion is needed.
    std::vector<Integer> scope;for(int i=0;i<81;++i)scope.emplace_back(i);
    AdaptiveFactor parity(WalshSpectrum(scope,{{0,2},{(Integer(1)<<81)-1,3}}));
    CHECK(parity.decomposed().size()==1);
    const auto contracted=ContractionPlan::refine({parity});
    for(const auto& f:contracted) CHECK(f.variables().empty());
    CHECK(product(contracted,0)==Number(Integer(1)<<82));
    AdaptiveFactor constant_dd(DecisionDiagram::from_walsh(WalshSpectrum(scope,{{0,3}})));
    CHECK(constant_dd.decomposed().size()==81);
    CHECK(product(ContractionPlan::refine({constant_dd}),0)==Number(Integer(3)<<81));
}
void repeated_contraction() {
    // Eliminating x0 cancels an interaction and exposes independent x1,x2.
    // Their previously over-budget neighborhoods become contractible next.
    std::vector<AdaptiveFactor> fs{
        AdaptiveFactor(WalshSpectrum({0,1,2},{{0,2},{7,3}})),
        AdaptiveFactor(Factor{{1,3},{{0,1},{1,2},{2,3},{3,5}}}),
        AdaptiveFactor(Factor{{2,4},{{0,2},{1,3},{2,5},{3,7}}})};
    Number expected=0;
    for(Integer key=0;key<32;++key) expected=expected+product(fs,key);
    auto reduced=ContractionPlan::refine(fs,{},RepresentationPolicy{},3);
    for(const auto& f:reduced) CHECK(f.variables().empty());
    CHECK(product(reduced,0)==expected);
    // Retained variables and unobserved constant axes keep their multiplicity.
    auto retained=ContractionPlan::refine(fs,{3,4},RepresentationPolicy{},3);
    for(Integer out=0;out<4;++out) {
        Number marginal=0;
        for(Integer hidden=0;hidden<8;++hidden) marginal=marginal+product(fs,hidden|(out<<3));
        CHECK(product(retained,out<<3)==marginal);
    }
    auto again=ContractionPlan::refine(retained,{3,4},RepresentationPolicy{},3);
    for(Integer out=0;out<4;++out) CHECK(product(again,out<<3)==product(retained,out<<3));
    CHECK(ContractionPlan::refine({AdaptiveFactor(Factor{{0,1},{}})})[0].zero());
}
int main() {try {representations();repeated_contraction();std::cout<<checks<<" checks passed\n";}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
