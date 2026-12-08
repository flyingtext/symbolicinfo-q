#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("output peeling check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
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
 for(bool filtered:{false,true}){
  auto c=QuantumCircuit(TensorTrain::basis(3)).appended(Gate::h(0)).appended(Gate::cx(0,1)).end_layer()
   .appended(Gate::h(2)).appended(Gate::y(1)).appended(PhasePolynomial{{{2,Number::decimal("0.17").real()}}})
   .appended(WalshDiagonal{{{0,1},{4,Number::decimal("0.2")}}});
  if(filtered)c=c.appended(QuantumFilter{Predicate::subcube(1,1)});c=c.end_layer();
  const auto expected=dense(c);
  for(bool share:{true,false,true})for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true}){
   auto policy=optimization::Policy{}.with("0024",direct).with("0028",identities).with("0162",share).with("0034",enabled).with("0022",false).with("0014",false).with("0076",false);QueryPeeler p(c,policy);
   check(enabled?p.removed()>0:p.removed()==0);if(!enabled)check(p.prefix().operations()==c.operations());
   check(p.prefix().matrix_sharing()==share);
   for(const auto& op:p.prefix().operations())if(const auto* g=std::get_if<Gate>(&op))check(g->matrix_sharing()==share);
   check(p.prefix().layer_ends().size()==c.layer_ends().size());
   auto prefix=dense(p.prefix());AmplitudePlan plan(c,policy);check(enabled?plan.peeled_operations()>0:plan.peeled_operations()==0);
   for(unsigned k=0;k<8;++k){auto r=p.resolve(k);near(prefix[r.key.convert_to<unsigned>()]*r.factor,expected[k]);near(plan.evaluate(k),expected[k]);if(!enabled){check(r.key==k);near(r.factor,1);}}
   for(Integer bad:{Integer(-1),Integer(8)}){bool threw=false;try{p.resolve(bad);}catch(const std::out_of_range&){threw=true;}check(threw);}
  }
 }
 auto wide=QuantumCircuit(101).appended(Gate::y(100));Integer bit=Integer(1)<<100;
 for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true}){QueryPeeler p(wide,optimization::Policy{}.with("0024",direct).with("0028",identities).with("0034",enabled));for(Integer k:{Integer(0),bit}){auto r=p.resolve(k);check(r.key==(enabled?Integer(k^bit):k));near(r.factor,enabled?Gate::y(100).matrix()[k==0?1:2]:Number(1));}}
 std::cout<<"output peeling: ON/OFF dense oracle, layers, filters, phase, Walsh, amplitude plan and 101-bit keys passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
