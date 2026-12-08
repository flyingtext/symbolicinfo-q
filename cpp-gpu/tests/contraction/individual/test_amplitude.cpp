#include "../../test_support.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <future>
#include "carrier/contraction/deferred/back/ket_lowering.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"

namespace {
void near(const carrier::Number& a, const carrier::Number& b) {
    const auto error=(a-b).complex();
    CHECK(abs(error.real)<2e-5f);
    CHECK(abs(error.imag)<2e-5f);
}
}
void test_amplitude() {
    using namespace carrier;
    // Compare the exact H_raw-CZ-H_raw lowering against the original CX path,
    // including a nonzero basis, nonadjacent/reversed CX, and diagonal barriers.
    for(bool train:{false,true}) {
        QuantumCircuit source=train?QuantumCircuit(TensorTrain::basis(3,5)):QuantumCircuit(3,5);
        source=source.appended(Gate::h(0)).appended(GateLibrary::make("ry",{2},{0.37f}))
            .appended(Gate::cx(2,0)).appended(Gate::cx(0,1))
            .appended(PhasePolynomial{{{5,0.29f}}}).appended(Gate::h(1))
            .appended(WalshDiagonal{{{0,0.75f},{2,Complex{0.0f,0.25f}}}})
            .appended(Gate::cx(1,2)).appended(QuantumFilter{Predicate::subcube(1,1)})
            .appended(GateLibrary::make("rx",{0},{-0.19f}));
        std::vector<Number> oracle;
        for(Integer key=0;key<8;++key) oracle.push_back(AmplitudeEvaluator::evaluate(source,key));
        for(Integer key=0;key<8;++key) {
            std::size_t rewritten=0;
            const auto graph=KetLowering::diagonalized(source,key,&rewritten);
            CHECK(rewritten==3);
            auto query=FactorContraction(graph);
            near(query.contracted().result(),oracle[detail::index(key)]);
            auto compacted=ContractionPlan::compact(query.factors());
            ContractionPlan::Scopes scopes;for(const auto& f:compacted) scopes.push_back(f.variables());
            Number value=1;for(const auto& f:ContractionPlan::compile(scopes).execute(compacted,{})) value=value*f.at(0);
            near(value,oracle[detail::index(key)]);
        }
    }
        const auto initial=Carrier::quantum(3,5);
    CHECK(initial.amplitude("101")==Number(1));
    CHECK(initial.amplitude(Integer(4))==Number(0));
    CHECK(initial.amplitude(0)==Number(0));
    auto session=Carrier::quantum(2).session();
    session.gate("h",{0}).gate("cx",{0,1}).gate("s",{1});
    const Real h=1/sqrt(Real(2));
    near(session.amplitude("11"),Complex{0,h});
    CHECK(session.pending().empty());
    const auto snapshot=session.snapshot();
    near(snapshot.amplitude("00"),Number(h));
    near(snapshot.amplitude("01"),Number(0));
    session.gate("gphase",{},{0.31f});
    near(session.amplitude(Integer(3)),Complex{Real(-h*sin(0.31f)),Real(h*cos(0.31f))});
    auto filtered=snapshot.session();
    filtered.filter(Predicate::subcube(3,3));
    near(filtered.amplitude("11"),Complex{0,h}); // Raw amplitude, not renormalized.
    near(filtered.snapshot().distribution().marginal(3,3),Number(1));
    filtered.filter(Predicate::subcube(3,0));
    CHECK(filtered.amplitude("11").is_zero()); // Zero state has valid zero amplitudes.
    throws<std::domain_error>([&]{ filtered.snapshot().distribution(); });
    auto weighted=snapshot.session();
    weighted.walsh_filter({{0,Complex{0,Real(2)}}});
    near(weighted.amplitude("11"),Number(Real(-2*h)));
    auto y=Carrier::quantum(1).session(); y.gate("y",{0});
    near(y.amplitude("1"),Complex{0,1});
    auto invalid=snapshot.session(); invalid.gate("x",{0});
    for (const auto bits:{"", "0", "000", "2x", " 1", "0b11"})
        throws<std::invalid_argument>([&]{ invalid.amplitude(bits); });
    throws<std::out_of_range>([&]{ invalid.amplitude(Integer(-1)); });
    throws<std::out_of_range>([&]{ invalid.amplitude(Integer(4)); });
    CHECK(invalid.pending().size()==1);
    throws<std::logic_error>([]{ Carrier().amplitude(Integer(0)); });
    throws<std::out_of_range>([]{ FactorGraph::ket(QuantumCircuit(1),2); });
    // Wide product state: one ket network, no exponential state-vector allocation.
    QuantumCircuit wide(100);
    for (Integer q=0;q<100;++q) wide=wide.appended(Gate::h(q));
    auto start=AmplitudeEvaluator::contraction(wide,Integer(1)<<90);
    auto cursor=start;
    while (!cursor.complete()) cursor=cursor.advance(7);
    near(cursor.result(),Number(Real(1)/Real(Integer(1)<<50)));
    CHECK(start.eliminated()==0); CHECK(cursor.peak_entries()<=8);
    auto direct=FactorGraph::ket(wide,0), doubled=FactorGraph::born(wide,{Predicate::subcube((Integer(1)<<100)-1,0)});
    CHECK(direct.factors().size()<doubled.factors().size());
    std::string bits(100,'0'); bits[9]='1';
    CHECK(AmplitudeEvaluator::parse(wide,bits)==(Integer(1)<<90));
    const auto basis=Carrier::quantum(100,Integer(1)<<90);
    CHECK(basis.amplitude(bits)==Number(1));
    auto a=std::async(std::launch::async,[&]{return snapshot.amplitude("11");});
    auto b=std::async(std::launch::async,[&]{return snapshot.amplitude("00");});
    near(a.get(),Complex{0,h}); near(b.get(),Number(h));
    near(snapshot.amplitude("11"),Complex{0,h});
    const AmplitudePlan shared_plan(snapshot.circuit());
    const auto repeated=snapshot.amplitudes({3,0,3,1,0});
    for(std::size_t i=0;i<repeated.size();++i) near(repeated[i],shared_plan.evaluate(std::vector<Integer>{3,0,3,1,0}[i]));
    auto concurrent=std::async(std::launch::async,[&]{return shared_plan.evaluate(3);});
    near(shared_plan.evaluate(0),snapshot.amplitude(0)); near(concurrent.get(),snapshot.amplitude(3));

    // Fix the ket boundary before compacting a wide circuit with interference.
    // Idle wires remain pinned and repeated queries preserve order and phase.
    auto entangled=QuantumCircuit(20);
    for(Integer q=0;q<5;++q) entangled=entangled.appended(Gate::h(q));
    for(Integer q=1;q<5;++q) entangled=entangled.appended(Gate::cx(q-1,q));
    entangled=entangled.appended(PhasePolynomial{{{21,0.37f}}})
        .appended(Gate::h(3)).appended(QuantumFilter{Predicate::subcube(16,0)});
    const std::vector<Integer> keys{0,7,0,Integer(1)<<19,16,3};
    const auto baseline=AmplitudePlan(entangled,optimization::Policy{}.with("0186",false)).evaluate_many(keys);
    const auto pinned=AmplitudePlan(entangled,optimization::Policy{}.with("0186",true)).evaluate_many(keys);
    for(std::size_t i=0;i<keys.size();++i) near(pinned[i],baseline[i]);
    CHECK(pinned[3].is_zero());
    CHECK(pinned[4].is_zero());

}
