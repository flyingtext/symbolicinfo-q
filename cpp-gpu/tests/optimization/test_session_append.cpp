#include "../../src/dynamics/dynamics/front/session-batch-append/strategy.hpp"
#include "carrier/contraction/dynamics/front/session_compiler.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("session append check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 std::vector<SessionOperation> ops{LayerBoundary{},Gate::h(0),LayerBoundary{},LayerBoundary{},Gate::y(0),SetRegister{7},Gate::x(0),LayerBoundary{}};
 auto expected=QuantumCircuit(1).end_layer().appended(Gate::h(0)).end_layer().end_layer().appended(Gate::y(0));
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0042",enabled);const auto& strategy=optimization::session_append(policy);
  check(strategy.semantic()==optimization::Semantic::dynamics && strategy.engine()==optimization::Engine::dynamics);
  QuantumCircuit c(1);auto consumed=strategy.execute({c,ops,0});check(consumed==(enabled?5u:0u));
  check(c.operations()==(enabled?expected.operations():std::vector<QuantumOperation>{}));
  check(c.layer_ends()==(enabled?std::vector<std::size_t>{0,1,1}:std::vector<std::size_t>{}));
  check(strategy.execute({c,ops,5})==0);check(strategy.execute({c,ops,ops.size()})==0);
  auto owner=Carrier::quantum(1).with_optimizations(policy);auto result=SessionCompiler::compile(owner,ops);
  std::array<Number,2> state{1,0};for(auto gate:{Gate::h(0),Gate::y(0),Gate::x(0)}){auto m=gate.matrix();state={m[0]*state[0]+m[1]*state[1],m[2]*state[0]+m[3]*state[1]};}
  for(unsigned k=0;k<2;++k)near(result.amplitude(k),state[k]);near(owner.amplitude(0),1);near(owner.amplitude(1),0);
  bool threw=false;try{SessionCompiler::compile(owner,{Gate::h(0),Gate::x(2)});}catch(const std::exception&){threw=true;}check(threw);near(owner.amplitude(0),1);
 }
 QuantumCircuit original(1);for(auto ends:{std::vector<std::size_t>{2},std::vector<std::size_t>{1,0}}){bool threw=false;try{original.appended_layers({Gate::h(0)},ends);}catch(const std::invalid_argument&){threw=true;}check(threw);check(original.operations().empty());}
 auto bulk=original.appended_layers({Gate::h(0),Gate::y(0)},{0,1,1,2});check(bulk.operations().size()==2);check(bulk.layer_ends()==std::vector<std::size_t>({0,1,1,2}));
 std::cout<<"session append: ON/OFF collection, command barrier, ordered gates, duplicate/empty layers, immutable publication and invalid input passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
