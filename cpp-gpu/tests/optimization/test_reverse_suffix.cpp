#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location loc=std::source_location::current()){if(!b)throw std::runtime_error("reverse suffix check failed at line "+std::to_string(loc.line()));}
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
 auto c=QuantumCircuit(TensorTrain::basis(3)).appended(Gate::h(2)).end_layer()
  .appended(QuantumFilter{Predicate::subcube(4,4)}).end_layer()
  .appended(Gate::h(0)).appended(Gate::y(1)).appended(Gate::cx(0,1)).end_layer();
 auto expected=dense(c);
 for(bool share:{true,false,true})for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0024",direct).with("0028",identities).with("0162",share).with("0032",enabled).with("0034",false).with("0022",false).with("0014",false).with("0076",false);
  ReverseSuffixCache cache(c,8,32,4,policy);check(cache.active()==enabled);
  check(cache.stats().operations==(enabled?3:0));
  if(!enabled)check(cache.prefix().operations()==c.operations());
  check(cache.prefix().layer_ends()==(enabled?std::vector<std::size_t>{1,2,2}:c.layer_ends()));
  auto graph=FactorGraph::ket_open(cache.prefix());
  auto eval=[&](unsigned k){auto f=FactorContraction(graph,RepresentationPolicy{.optimizations=policy});return (cache.active()?f.with_observations(cache.observations(graph,k)):FactorContraction(FactorGraph::ket(c,k))).contracted().result();};
  near(eval(0),expected[0]);near(eval(4),expected[4]); // spectator bit shares boundary
  if(enabled){check(cache.stats().misses==1);check(cache.stats().hits==1);check(cache.stats().cells==4);}
  for(unsigned k=0;k<8;++k)near(eval(k),expected[k]);
  if(enabled){check(cache.stats().evictions>0);check(cache.stats().entries==1);check(cache.stats().cells==4);}
  else {check(cache.stats().hits==0 && cache.stats().misses==0 && cache.stats().cells==0);}
  AmplitudePlan plan(c,policy);check(plan.suffix_statistics().operations==(enabled?3:0));
  for(unsigned k=0;k<8;++k)near(plan.evaluate(k),expected[k]);
  check(enabled?plan.suffix_statistics().misses>0:plan.suffix_statistics().misses==0);
 }
 for(unsigned cells:{0u,3u,4u}){
  ReverseSuffixCache cache(c,8,32,cells);auto g=FactorGraph::ket_open(cache.prefix());
  for(unsigned repeat=0;repeat<2;++repeat)near(FactorContraction(g).with_observations(cache.observations(g,4)).contracted().result(),expected[4]);
  check(cache.stats().entries==(cells==4?1:0));check(cache.stats().hits==(cells==4?1:0));
 }
 for(unsigned wires:{0u,1u,2u})for(unsigned ops:{0u,1u,2u,3u}){
  ReverseSuffixCache cache(c,wires,ops);check(cache.active()==(wires==2 && ops>0));
  check(cache.stats().operations==(wires==2?ops:0));
  auto g=FactorGraph::ket_open(cache.prefix());for(unsigned k=0;k<8;++k)near((cache.active()?FactorContraction(g).with_observations(cache.observations(g,k)):FactorContraction(FactorGraph::ket(c,k))).contracted().result(),expected[k]);
 }
 std::cout<<"reverse suffix: ON/OFF dense oracle, runtime route, spectator reuse, eviction, cell/wire/operation budgets and layers passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
