#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/representation/deferred/middle/circuit_compile_checkpoint.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
using namespace carrier;
int main(){try{

 for(bool reuse:{true,false,true})for(bool identities:{true,false,true}) {
  auto policy=optimization::Policy{}.with("0011",reuse).with("0028",identities);
  auto session=Carrier::quantum(2).with_optimizations(policy).session();
  auto batch=session.batch();batch.walsh_transform(1);batch.gate("cx",{0,1});
  auto state=batch.compile();
  const auto amplitude=Gate::h(0).matrix()[0];
  for(unsigned key=0;key<4;++key) {
   auto error=(state.amplitude(key)-(key==0 || key==3?amplitude:Number(0))).complex();
   using std::abs;if(abs(error.real)+abs(error.imag)>Real(0.00001))throw std::runtime_error("named batch policy amplitude mismatch");
  }
 }
 for(const auto& signature:GateLibrary::catalog()) {
  std::vector<Integer> wires;for(Integer q=0;q<signature.qubits;++q)wires.push_back(q);
  std::vector<Real> angles(detail::index(signature.parameters),Real(0.25));
  auto reference=GateLibrary::make(signature.name,wires,angles);
  for(bool reuse:{true,false,true})for(bool identities:{true,false,true}) {
   const auto policy=optimization::Policy{}.with("0011",reuse).with("0028",identities);
   auto actual=GateLibrary::make(signature.name,wires,angles,policy);
   std::vector<Number> cells(reference.matrix().begin(),reference.matrix().end());
   Gate validated(wires,cells,policy);
   for(auto& cell:cells)cell=Number(0);
   bool rejected=false;try{Gate invalid(wires,cells,policy);}catch(const std::invalid_argument&){rejected=true;}
   if(!rejected)throw std::runtime_error("gate validation accepted zero matrix");

   for(std::size_t i=0;i<reference.matrix().size();++i) {
    auto delta=(actual.matrix()[i]-reference.matrix()[i]).complex();
    using std::abs;if(abs(delta.real)+abs(delta.imag)>Real(0.00001))throw std::runtime_error("gate factory policy mismatch");
   }
   (void)GateLibrary::deferred(signature.name,wires,angles,policy);
  }
 }

 auto require=[](bool ok){if(!ok)throw std::runtime_error("matrix sharing policy check failed");};
 const auto raw=QuantumCircuit(2).appended(Gate::h(0)).end_layer().appended(Gate::cx(0,1)).end_layer();
 for(bool share:{true,false,true}) {
  const auto policy=optimization::Policy{}.with("0162",share);
  auto selected=raw.with_matrix_sharing(share);auto copied=selected;
  require(selected.matrix_sharing()==share);
  for(unsigned i=0;i<selected.operations().size();++i){
   const auto& a=std::get<Gate>(selected.operations()[i]);const auto& b=std::get<Gate>(copied.operations()[i]);
   require(a.matrix_sharing()==share && b.matrix_sharing()==share);
   require((&a.matrix()==&b.matrix())==share);require(a==b);
  }
  auto controlled=Gate::controlled(1,Gate::h(0).with_matrix_sharing(share));
  require(controlled.matrix_sharing()==share);
  auto controlled_copy=controlled;require((&controlled.matrix()==&controlled_copy.matrix())==share);
  auto assert_storage=[&](const QuantumCircuit& circuit) {
   require(circuit.matrix_sharing()==share);
   for(const auto* part:{&circuit,&circuit.layer_source()}) for(const auto& op:part->operations())
    if(const auto* gate=std::get_if<Gate>(&op))require(gate->matrix_sharing()==share);
  };
  assert_storage(CircuitCompiler::compile(raw,policy));
  assert_storage(CircuitCompiler::search(raw,1,8,4,128,nullptr,policy));
  CircuitCompileCheckpoint slice(raw,policy);assert_storage(slice.snapshot());
  while(!slice.complete()){slice=slice.advance(1);assert_storage(slice.snapshot());}
  auto queued=Carrier::quantum(2).with_optimizations(policy).session();
  const auto gate=Gate::h(0);queued.gate(gate);
  auto first=queued.pending(),second=queued.pending();
  const auto& a=std::get<Gate>(first[0]);const auto& b=std::get<Gate>(second[0]);
  require(a.matrix_sharing()==share && (&a.matrix()==&b.matrix())==share);
  auto batch=queued.batch();batch.gate("x",{1});
  auto staged=batch.pending(),staged_copy=batch.pending();
  require(std::get<Gate>(staged[0]).matrix_sharing()==share);
  require((&std::get<Gate>(staged[0]).matrix()==&std::get<Gate>(staged_copy[0]).matrix())==share);
  batch.publish();for(const auto& op:queued.pending())if(const auto* g=std::get_if<Gate>(&op))require(g->matrix_sharing()==share);
  for(unsigned key=0;key<4;++key){
   auto graph=FactorGraph::born(raw,{Predicate::subcube(3,key)},policy);
   auto value=FactorContraction(graph,RepresentationPolicy{.optimizations=policy}).contracted().result();
   require(std::abs(value.real()-(key==0||key==3?Real(0.5):Real(0)))<Real(0.00001));
  }
  ProbabilityContraction probability(raw,{},policy);
  for(unsigned key=0;key<4;++key)require(std::abs(probability.mass(Predicate::subcube(3,key))-(key==0||key==3?Real(0.5):Real(0)))<Real(0.00001));
  auto compiled=selected.compile(policy);
  auto switched=compiled.compile(policy.with("0162",!share));
  require(switched.matrix_sharing()==!share);
  for(const auto* circuit:{static_cast<const QuantumCircuit*>(&switched),&switched.layer_source()})for(const auto& op:circuit->operations())
   if(const auto* gate=std::get_if<Gate>(&op))require(gate->matrix_sharing()==!share);
  auto appended=selected.appended_many({Gate::x(1)});
  require(std::get<Gate>(appended.operations().back()).matrix_sharing()==share);
  auto carrier=Carrier::quantum(2).with_optimizations(policy);auto session=carrier.session();
  session.gate(Gate::h(0));session.gate(Gate::cx(0,1));session.compile();auto snapshot=session.snapshot();
  require(snapshot.circuit().matrix_sharing()==share);
  for(unsigned key=0;key<4;++key){
   const auto expected=key==0||key==3?Gate::h(0).matrix()[0]:Number(0);
   const auto delta=(snapshot.amplitude(key)-expected).complex();
   require(std::abs(delta.real)+std::abs(delta.imag)<Real(0.00001));
  }
 }

 for(bool reuse:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true}){
  const auto policy=optimization::Policy{}.with("0011",reuse).with("0028",identities).with("0076",enabled);
  const Gate x({0},{Number(Real(0)),Number(Real(1)),Number(Real(1)),Number(Real(0))}), other({1},{Number(Real(0)),Number(Real(1)),Number(Real(1)),Number(Real(0))});
  for(bool disjoint:{false,true}) {
   auto raw=QuantumCircuit(2).appended(x);if(disjoint)raw=raw.appended(other);raw=raw.appended(x);
   CircuitCompileCheckpoint slice(raw,policy);while(!slice.complete())slice=slice.advance(1);
   const auto expected=enabled?(disjoint?1u:0u):(disjoint?3u:2u);
   if(slice.snapshot().operations().size()!=expected)throw std::runtime_error("fusion structure mismatch");
   auto session=Carrier::quantum(2).with_optimizations(policy).session();session.gate("x",{0});if(disjoint)session.gate("x",{1});session.gate("x",{0});auto state=session.compile();
   if(state.optimizations()!=policy)throw std::runtime_error("session lost fusion policy");
   for(unsigned key=0;key<4;++key){
    const Number value(key==(disjoint?2u:0u)?1:0);
    if(AmplitudePlan(slice.snapshot(),policy).evaluate(key)!=value || state.amplitude(key)!=value)throw std::runtime_error("fusion amplitude mismatch");
   }
  }
 }

 for(bool reuse:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true}) {
  const auto policy=optimization::Policy{}.with("0011",reuse).with("0028",identities).with("0076",enabled);
  const Gate x({0},{Number(Real(0)),Number(Real(1)),Number(Real(1)),Number(Real(0))});
  for(bool filter:{false,true}) {
   auto raw=QuantumCircuit(2).appended(x);
   if(filter)raw=raw.appended(QuantumFilter{Predicate::subcube(1,1)});
   else raw=raw.appended(Gate::cx(0,1));
   raw=raw.appended(x);
   CircuitCompileCheckpoint slice(raw,policy);while(!slice.complete())slice=slice.advance(1);
   if(slice.snapshot().operations().size()!=3)throw std::runtime_error("fusion crossed a barrier");
   for(unsigned key=0;key<4;++key) {
    const auto z=AmplitudePlan(slice.snapshot(),policy).evaluate(key).complex();
    const Real expected=key==(filter?0u:2u)?Real(1):Real(0);
    using std::abs;if(abs(z.real-expected)+abs(z.imag)>Real(0.0001))throw std::runtime_error("barrier amplitude mismatch");
   }
  }
  auto raw=QuantumCircuit(1).appended(Gate::h(0)).appended(Gate::h(0));
  CircuitCompileCheckpoint slice(raw,policy);while(!slice.complete())slice=slice.advance(1);
  if(slice.snapshot().operations().size()!=(enabled?0u:2u))throw std::runtime_error("Hadamard ON/OFF structure mismatch");
 }
 std::cout<<"local fusion ON/OFF: neighboring and disjoint gates, session policy and amplitude oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
