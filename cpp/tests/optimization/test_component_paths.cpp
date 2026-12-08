#include "../../src/contraction/deferred/middle/product-and-component-paths/strategy.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location loc=std::source_location::current()){if(!b)throw std::runtime_error("component paths check failed at line "+std::to_string(loc.line()));}
void near(Number a,Number b,std::source_location loc=std::source_location::current()){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()),loc);}
std::vector<Number> dense(const QuantumCircuit& c){
 std::vector<Number> a(8);for(unsigned k=0;k<8;++k)a[k]=c.initial_state()?c.initial_state()->amplitude(k):Number(Integer(k)==c.basis()?1:0);
 for(const auto& op:c.operations()){
  if(const auto* g=std::get_if<Gate>(&op)){
   std::vector<Number> b(8);unsigned mask=0;for(const auto& q:g->targets())mask|=1u<<q.convert_to<unsigned>();
   const unsigned n=1u<<g->targets().size();
   for(unsigned out=0;out<8;++out)for(unsigned in=0;in<8;++in)if((out&~mask)==(in&~mask)){
    unsigned r=0,s=0;for(unsigned j=0;j<g->targets().size();++j){auto q=g->targets()[j].convert_to<unsigned>();r|=((out>>q)&1)<<j;s|=((in>>q)&1)<<j;}
    b[out]=b[out]+g->matrix()[r*n+s]*a[in];
   }a=std::move(b);
  }else for(unsigned k=0;k<8;++k){
   if(const auto* p=std::get_if<PhasePolynomial>(&op)){for(auto [mask,z]:p->trigonometric_terms()){unsigned bits=(mask&Integer(k)).convert_to<unsigned>();bool odd=false;while(bits){odd=!odd;bits&=bits-1;}if(odd)z.imag=-z.imag;a[k]=a[k]*Number(z);}}
   else if(const auto* w=std::get_if<WalshDiagonal>(&op)){Number v;for(auto [mask,x]:w->coefficients){unsigned bits=(mask&Integer(k)).convert_to<unsigned>();bool odd=false;while(bits){odd=!odd;bits&=bits-1;}v=v+(odd?-x:x);}a[k]=a[k]*v;}
   else if(!std::get<QuantumFilter>(op).event.matches(k))a[k]=0;
  }
 }return a;
}
int main(){try{
 auto circuit=QuantumCircuit(3).appended(Gate::h(0)).appended(Gate::cx(0,1)).appended(Gate::y(1)).appended(Gate::h(2)).appended(QuantumFilter{Predicate::subcube(4,0)});
 auto expected=dense(circuit);
 const Integer wide=Integer(1)<<100;std::vector<Integer> outputs{0,1,wide,wide+1};
 std::vector<Factor> factors{{{0,1},{{0,1},{1,2},{2,3},{3,5}}},{{wide,wide+1},{{0,2},{1,4},{2,1},{3,3}}}};
 const int av[]={1,2,3,5},bv[]={2,4,1,3};
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0015",enabled).with("0022",false).with("0014",false).with("0076",false).with("0107",false).with("0108",false);
  auto product=ProductStateSum::compile(circuit,16,policy);check(bool(product)==enabled);
  AmplitudePlan amplitude(circuit,policy);ProbabilityContraction probability(circuit,{},policy);
  for(unsigned key=0;key<8;++key){near(amplitude.evaluate(key),expected[key]);near(Number(probability.mass(Predicate::subcube(7,key))),expected[key]*conjugate(expected[key]));if(product)near(product->amplitude(key),expected[key]);}
  auto graph=FactorGraph::from_factors(factors,outputs);FactorContraction c(graph,RepresentationPolicy{.optimizations=policy});
  for(unsigned mask=0;mask<16;++mask)for(unsigned pattern=0;pattern<16;++pattern)if((pattern&mask)==pattern){
   Number oracle;for(unsigned key=0;key<16;++key)if((key&mask)==pattern)oracle=oracle+Number(av[key&3]*bv[key>>2]);
   auto mass=c.product_mass(outputs,mask,pattern);check(bool(mass)==enabled);if(mass)near(*mass,oracle);
   near(c.with_observations(graph.observations({Predicate::subcube(mask,pattern)})).contracted().result(),oracle);
  }
  const auto& strategy=optimization::component_strategy(policy);
  check(strategy.semantic()==optimization::Semantic::deferred && strategy.engine()==optimization::Engine::contraction);
  auto split=strategy.contract(c,{},1,0,0);check(bool(split)==enabled);if(split)near(split->result(),110);
  near(c.contracted({},1).result(),110);
  auto connected=FactorGraph::from_factors({factors[0],Factor{{1,wide},{{0,1},{1,2},{2,3},{3,7}}}}, {0,1,wide});
  FactorContraction joint(connected,RepresentationPolicy{.optimizations=policy});check(!strategy.contract(joint,{},1,0,0));check(!joint.product_mass({0,1,wide},0,0));
  bool threw=false;try{c.product_mass(outputs,-1,0);}catch(const std::invalid_argument&){threw=true;}check(threw);
 }
 std::cout<<"component paths: three ON/OFF routes, dense amplitudes/probabilities, exhaustive independent masses, connected rejection, wide IDs and scope budget passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
