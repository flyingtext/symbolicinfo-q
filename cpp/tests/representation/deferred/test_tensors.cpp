#include "../../test_support.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <future>
#include <barrier>
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "../../../src/representation/individual/back/packed_storage.hpp"
#include "carrier/contraction/deferred/middle/functional_reducer.hpp"
#include "carrier/contraction/deferred/middle/equivalence_reducer.hpp"
namespace {
using namespace carrier;
Number lookup(const Factor& f,const Integer& key) { auto it=f.entries.find(key);return it==f.entries.end()?Number(0):it->second; }
}
void test_tensors() {
    using namespace carrier;
    // Byte assembly must reproduce the independent big-integer shift encoder.
    for(std::size_t bits=1;bits<=130;++bits) for(std::size_t key_bits:{std::size_t(0),std::size_t(7)}) {
        const Layout layout{key_bits,bits,1,0};
        detail::PackedStorage::Values values{{0,Number(-1)},{3,Number(0)},{6,Number(-1)}};
        detail::PackedStorage packed(layout,values);
        Integer reference=0;std::size_t slot=0;
        for(const auto& [key,value]:values) {
            Integer record=value.is_zero()?0:4;
            const auto position=key_bits==0?detail::index(key):slot++;
            if(key_bits==0) ++record; else record|=(key+1)<<(bits+2);
            reference|=record<<(position*(key_bits+bits+2));
        }
        CHECK(packed.payload()==reference); CHECK(packed.values()==values);
        auto index=packed.index_bytes(); CHECK(index==packed.index_bytes());
        for(const auto& [key,value]:values) CHECK(packed.at(key,index.get())==value);
        detail::PackedStorage empty(layout); CHECK(empty.values().empty()); CHECK(empty.payload()==0);
    }
    for(unsigned width:{0u,1u,31u,64u,129u,4096u}) {
        const Integer modulus=Integer(1)<<width;
        for(Integer key:{Integer(0),Integer(3),Integer((Integer(1)<<4100)+3),Integer(-7)}) {
            Integer remainder=key%modulus;if(remainder<0) remainder+=modulus;
            CHECK(Predicate::modulo(modulus,remainder).matches(key));
            CHECK(!Predicate::modulo(modulus,-1).matches(key));
        }
    }
    // Compile-time basis frames and product sums versus the uncompiled factor graph.
    auto framed=QuantumCircuit(3).appended(Gate::h(0)).appended(Gate::h(1))
        .appended(Gate::cx(0,1)).appended(Gate::h(0)).appended(Gate::h(1));
    const auto compiled_frame=framed.compile();
    CHECK(compiled_frame.operations().size()==1);
    auto product=ProductStateSum::compile(framed); CHECK(product.has_value());
    for(Integer key=0;key<8;++key) {
        const auto expected=FactorContraction(FactorGraph::ket(framed,key)).contracted().result();
        const auto actual=FactorContraction(FactorGraph::ket(compiled_frame,key)).contracted().result();
        CHECK(abs((actual-expected).complex().real)<Real("1e-80"));
        CHECK(abs((product->amplitude(key)-expected).complex().real)<Real("1e-80"));
    }
    auto phase=QuantumCircuit(3).appended(Gate::h(0)).appended(Gate::h(1))
        .appended(PhasePolynomial{{{0,Real("0.3")},{3,Real("0.7")}}})
        .appended(WalshDiagonal{{{6,Complex{Real("0.2"),Real("0.4")}},{7,Complex{Real("0.6"),Real("-0.1")}}}});
    auto sum=ProductStateSum::compile(phase); CHECK(sum.has_value());
    for(Integer mask=0;mask<8;++mask) for(Integer pattern=0;pattern<8;++pattern) if((pattern&mask)==pattern) {
        Number expected=0;
        for(Integer key=0;key<8;++key) if((key&mask)==pattern) {
            auto amplitude=FactorContraction(FactorGraph::ket(phase,key)).contracted().result();
            expected=expected+amplitude*conjugate(amplitude);
        }
        const auto difference=(sum->mass(mask,pattern)-expected).complex();
        CHECK(abs(difference.real)<Real("1e-80"));CHECK(abs(difference.imag)<Real("1e-80"));
    }
    CHECK(!ProductStateSum::compile(phase,1));
    CHECK(!ProductStateSum::compile(QuantumCircuit(1),0));
    // Simultaneous first queries cannot wait on a lock held by a pool submitter.
    ProbabilityContraction raced(phase,{});
    const auto count=std::max(std::size_t(2),Parallel::concurrency());
    std::barrier start(static_cast<std::ptrdiff_t>(count));
    std::vector<std::future<Real>> masses;
    for(std::size_t i=0;i<count;++i) masses.push_back(std::async(std::launch::async,[&,i] {
        start.arrive_and_wait();return raced.mass(Predicate::between(Integer(i%2),Integer(i%2+2)));
    }));
    for(std::size_t i=0;i<count;++i) CHECK(masses[i].get()==raced.mass(Predicate::between(Integer(i%2),Integer(i%2+2))));
    // Shared cut dependencies become an outer network; all branches are summed.
    Factor triangle_a{{0,1},{{0,Complex{1,2}},{1,3},{2,-2},{3,4}}};
    Factor triangle_b{{1,2},{{0,2},{1,Complex{2,-1}},{2,5},{3,-1}}};
    Factor triangle_c{{0,2},{{0,3},{1,-2},{2,7},{3,Complex{1,1}}}};
    auto triangle=FactorContraction(FactorGraph::from_factors({triangle_a,triangle_b,triangle_c}));
    const auto unsliced=triangle.contracted().result();
    CHECK(triangle.contracted({},0,32768).result()==unsliced);
    CHECK(triangle.contracted({},1,32768).result()==unsliced);
    CHECK(triangle.contracted({},0,1).result()==unsliced); // insufficient memo falls back
    CHECK(triangle.contracted({},100,32768,Integer(1)).result()==unsliced);
    CHECK(triangle.contracted({},100,0,Integer(1)).result()==unsliced);
    const auto pair=triangle.split(2);
    for(std::size_t bit=0;bit<2;++bit) {
        auto retained=triangle.contracted({2},0,32768);
        auto conditions=FactorGraph::from_factors({Factor{{2},{{Integer(bit),1}}}});
        CHECK(retained.with_observations(conditions).contracted().result()==pair[bit]);
    }
    throws<std::invalid_argument>([&]{triangle.contracted({},100,0,Integer(-1));});
    // Exhaust every two-input Boolean relation and every nonempty partial support.
    for(unsigned function=0;function<16;++function) for(unsigned support=1;support<16;++support) {
        Factor relation{{0,1,2},{}};
        Number expected=0;
        for(unsigned in=0;in<4;++in) if(support&(1u<<in)) {
            const unsigned out=(function>>in)&1;
            const Number weight(Complex{Real(in+1),Real(int(in)-2)});
            relation.entries.emplace(Integer(in+4*out),weight);
            expected=expected+weight*Number(out?3:2)*Number((in&1)?5:1);
        }
        const std::vector<Factor> source{relation,Factor{{2},{{0,2},{1,3}}},Factor{{0},{{0,1},{1,5}}}};
        const auto reduced=FunctionalReducer::reduce(source,{0,1});
        for(const auto& factor:reduced) CHECK(std::find(factor.variables.begin(),factor.variables.end(),Integer(2))==factor.variables.end());
        CHECK(FactorContraction(FactorGraph::from_factors(reduced)).contracted().result()==expected);
    }
    auto orphan=FunctionalReducer::reduce({Factor{{0,1,2},{{0,1},{1,1},{2,1},{7,1}}}},{0,1});
    CHECK(FactorContraction(FactorGraph::from_factors(orphan)).contracted().result()==Number(4));
    const auto cycle=EquivalenceReducer::reduce({Factor{{0,1},{{0,1},{3,1}}},Factor{{1,2},{{0,1},{3,1}}},Factor{{0,2},{{1,1},{2,1}}}},{});
    CHECK(FactorContraction(FactorGraph::from_factors(cycle)).contracted().result().is_zero());
    const auto equality=EquivalenceReducer::reduce({Factor{{0,1},{{0,1},{3,1}}}},{});
    CHECK(FactorContraction(FactorGraph::from_factors(equality)).contracted().result()==Number(2));
    for(unsigned seed=0;seed<12;++seed) {
        Factor f{{0,1,2,3},{}},g{{0,1,2,3},{}};
        for(unsigned x=0;x<16;++x) {
            Number a(Integer((x*x+seed*3)%7)-3), b(Complex{Real((x+seed)%3),Real(int((x*3+seed)%5)-2)});
            if(!a.is_zero()) f.entries.emplace(Integer(x),a);
            if(!b.is_zero()) g.entries.emplace(Integer(x),b);
        }
        auto fw=WalshSpectrum::from_sparse(f,4096),gw=WalshSpectrum::from_sparse(g,4096);
        auto fd=DecisionDiagram::from_sparse(f),gd=DecisionDiagram::from_walsh(gw);
        auto product_w=fw.multiplied(gw); auto product_d=fd.multiplied(gd);
        auto restored=fd.walsh(4096); auto values=fw.sparse(4096);
        for(Integer x=0;x<16;++x) {
            CHECK(fw.at(x)==lookup(f,x)); CHECK(fd.at(x)==lookup(f,x));
            CHECK(restored.at(x)==lookup(f,x)); CHECK(lookup(values,x)==lookup(f,x));
            CHECK(product_w.at(x)==lookup(f,x)*lookup(g,x));
            CHECK(product_d.at(x)==lookup(f,x)*lookup(g,x));
        }
        for(Integer variable=0;variable<4;++variable) {
            auto w=fw.summed(variable); auto d=fd.summed(variable);
            auto position=variable.convert_to<unsigned>();
            for(Integer x=0;x<8;++x) {
                Integer low=(x & ((Integer(1)<<position)-1)) | ((x>>position)<<(position+1));
                auto expected=lookup(f,low)+lookup(f,low|(Integer(1)<<position));
                CHECK(w.at(x)==expected); CHECK(d.at(x)==expected);
            }
        }
        Number norm=0,spectral=0;
        for(const auto& [x,c]:f.entries) { (void)x;norm=norm+c*conjugate(c); }
        for(const auto& [x,c]:fw.coefficients()) { (void)x;spectral=spectral+c*conjugate(c); }
        CHECK(norm==Number(16)*spectral);
    }
    // Canonical scopes, overlapping variables and all combinations of backends.
    Factor a{{5,1},{{0,1},{1,2},{2,3},{3,4}}}, b{{5,9},{{0,2},{1,1},{2,-1},{3,3}}};
    std::vector<AdaptiveFactor> as{AdaptiveFactor(a),AdaptiveFactor(WalshSpectrum::from_sparse(a,100)),AdaptiveFactor(DecisionDiagram::from_sparse(a))};
    std::vector<AdaptiveFactor> bs{AdaptiveFactor(b),AdaptiveFactor(WalshSpectrum::from_sparse(b,100)),AdaptiveFactor(DecisionDiagram::from_sparse(b))};
    for(const auto& x:as) for(const auto& y:bs) {
        auto result=x.multiplied(y);
        CHECK(result.variables()==std::vector<Integer>({1,5,9}));
        for(Integer key=0;key<8;++key) {
            Integer ka=((key>>1)&1) | ((key&1)<<1),kb=((key>>1)&1) | (((key>>2)&1)<<1);
            CHECK(result.at(key)==lookup(a,ka)*lookup(b,kb));
        }
    }
    std::vector<Integer> scope;
    for(Integer q=0;q<128;++q) scope.push_back(q);
    WalshSpectrum wide(scope,{{0,2},{Integer(1)<<90,3}});
    auto dd=DecisionDiagram::from_walsh(wide);
    CHECK(dd.nodes()==3); // 127 irrelevant variables are skipped.
    CHECK(dd.summed(0).at(0)==Number(10));
    CHECK(dd.summed(90).at(0)==Number(4));
    CHECK(wide.summed(90).coefficients().size()==1);
    CHECK(dd.walsh(100).coefficients()==wide.coefficients());
    throws<ConversionLimit>([&]{dd.sparse(4096);});
    throws<ConversionLimit>([&]{DecisionDiagram::from_walsh(wide,0);});
    throws<std::invalid_argument>([]{WalshSpectrum({1,1},{{0,1}});});
    throws<std::invalid_argument>([]{WalshSpectrum({1},{{2,1}});});
    throws<std::invalid_argument>([&]{dd.summed(200);});
    Factor repeated{{0,1,2,3,4,5},{}};
    for(Integer x=0;x<64;++x) repeated.entries.emplace(x,Number((x&1)!=0?2:1));
    auto spectral=AdaptiveFactor(repeated).optimized({true,true,8192,4});
    CHECK(spectral.backend()==TensorBackend::walsh); CHECK(spectral.units()==2);
    Factor threshold{{0,1,2,3,4,5,6,7},{}};
    for(Integer x=0;x<127;++x) threshold.entries.emplace(x,1);
    auto compact=AdaptiveFactor(threshold).optimized();
    CHECK(compact.backend()==TensorBackend::dd); CHECK(compact.units()<20);
    auto retained=AdaptiveFactor(threshold).optimized({true,true,1,0});
    CHECK(retained.backend()==TensorBackend::sparse); CHECK(retained.units()==127);
    CHECK(compact.optimized().units()==compact.units());
    Factor alternating{threshold.variables,{},std::map<Integer,Number>{{0,Number::decimal("1.5")},{1,Number::decimal("-0.5")}}};
    auto mixed=FactorContraction(FactorGraph::from_factors({threshold,alternating}));
    auto original=mixed;
    while(!mixed.complete()) mixed=mixed.advance(1);
    CHECK(mixed.result()==Number(190));
    CHECK(mixed.walsh_steps()>0); CHECK(mixed.dd_steps()>0);
    CHECK(original.eliminated()==0);
    auto worker=std::async(std::launch::async,[&]{return dd.summed(90).at(0);});
    CHECK(worker.get()==wide.summed(90).at(0));
    CHECK(dd.at(0)==Number(5));
    // Terminal indexing must preserve cross-type equality without collapsing
    // arbitrary integers that round to the same 100-digit decimal value.
    auto equal=DecisionDiagram::from_sparse(Factor{{0},{{0,1},{1,Complex{1,0}}}});
    CHECK(equal.nodes()==1);
    const Integer huge=Integer(1)<<600;
    auto distinct=DecisionDiagram::from_sparse(Factor{{0},{{0,Number(huge)},{1,Number(Integer(huge+1))}}});
    CHECK(distinct.nodes()==3);
    CHECK(distinct.at(0)==Number(huge)); CHECK(distinct.at(1)==Number(Integer(huge+1)));
    // Dense complex Walsh spectra used to trigger quadratic terminal searches.
    std::map<Integer,Number> dense_coefficients;
    for (Integer k=0;k<256;++k)
        dense_coefficients.emplace(k,Complex{Real(sin(Real(k+1)/37)),Real(cos(Real(k+1)/53))});
    WalshSpectrum dense_spectrum({0,1,2,3,4,5,6,7},dense_coefficients);
    const auto dense_diagram=DecisionDiagram::from_walsh(dense_spectrum);
    for (Integer k=0;k<256;k+=17) {
        const auto error=(dense_diagram.at(k)-dense_spectrum.at(k)).complex();
        CHECK(abs(error.real)<Real("1e-75")); CHECK(abs(error.imag)<Real("1e-75"));
    }
    Factor overlap_a{{2,5,7,65,70,90},{}},overlap_b{{5,7,65,70,90,100},{}};
    for (Integer k=0;k<64;++k) {
        overlap_a.entries.emplace(k,Number(Integer(k+1)));
        overlap_b.entries.emplace(k,Number(Integer(2*k-1)));
    }
    const auto joined=AdaptiveFactor(overlap_a).multiplied(AdaptiveFactor(overlap_b),{false,false,0,4});
    CHECK(joined.units()==128);
    for (Integer key=0;key<128;++key)
        CHECK(joined.at(key)==Number(Integer(((key&63)+1)*(2*((key>>1)&63)-1))));

    // Legacy read-only marginal/cofactor kernels agree across all representations.
    Factor read{{2,7,100},{{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8}}};
    const std::vector<AdaptiveFactor> views{AdaptiveFactor(read),AdaptiveFactor(WalshSpectrum::from_sparse(read,1024)),AdaptiveFactor(DecisionDiagram::from_sparse(read))};
    for(Integer mask=0;mask<8;++mask) for(Integer pattern=0;pattern<8;++pattern) if((pattern&mask)==pattern) {
        Number expected;
        for(const auto& [key,value]:read.entries) if((key&mask)==pattern) expected=expected+value;
        for(const auto& view:views) CHECK(view.contract(mask,pattern)==expected);
    }
    for(const auto& view:views) for(bool bit:{false,true}) {
        auto reduced=view.conditioned(7,bit);
        for(Integer x=0;x<4;++x) CHECK(reduced.at(x)==view.at((x&1)|((x>>1)<<2)|(Integer(bit)<<1)));
    }
    // Dense exact integer Walsh multiplication uses FWHT without floating promotion.
    std::map<Integer,Number> x,y,expected_coeff;
    for(Integer i=0;i<64;++i) {x[i]=Integer(i*i-17);y[i]=Integer(2*i+3);}
    for(const auto& [i,a]:x) for(const auto& [j,b]:y) expected_coeff[i^j]=expected_coeff[i^j]+a*b;
    const auto fast=WalshSpectrum({0,1,2,3,4,5},x).multiplied(WalshSpectrum({0,1,2,3,4,5},y));
    for(const auto& [key,value]:expected_coeff) {CHECK(fast.coefficients().at(key)==value);CHECK(fast.coefficients().at(key).is_integer());}
    // Planned and exactly sliced executions sum every assignment, including complex values.
    Factor complex_factor{{7,100},{{0,Complex{1,2}},{1,3},{2,Complex{4,-1}},{3,-2}}};
    FactorContraction network(FactorGraph::from_factors({read,complex_factor}));
    auto ordinary=network; while(!ordinary.complete()) ordinary=ordinary.advance(1);
    CHECK(network.contracted().result()==ordinary.result());
    CHECK(network.contracted({},1).result()==ordinary.result());
    CHECK(network.contracted({100},1).split(100)==network.split(100));
    // Read-only DD traversal accounts for skipped levels without domain expansion.
    std::vector<Integer> wide_scope; for(Integer i=0;i<128;++i) wide_scope.push_back(i);
    const auto wide_diagram=DecisionDiagram::from_walsh(WalshSpectrum(wide_scope,{{0,3},{Integer(1)<<127,1}}));
    CHECK(wide_diagram.contract(Integer(1)<<127,Integer(1)<<127)==Number(Integer(1)<<128));

}
