#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location loc=std::source_location::current()){if(!b)throw std::runtime_error("product merge check failed at line "+std::to_string(loc.line()));}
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
 for(bool large_weight:{false,true})for(bool select_one:{false,true}){
  auto c=QuantumCircuit(3).appended(Gate({0},{Number::decimal("0.6"),Number::decimal("-0.8"),Number::decimal("0.8"),Number::decimal("0.6")}))
   .appended(WalshDiagonal{{{0,1},{1,large_weight?Number(3):Number::decimal("0.2")}}})
   .appended(Gate::h(0)).appended(QuantumFilter{Predicate::subcube(1,select_one?1:0)});
  auto expected=dense(c);
  for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true}){
   auto policy=optimization::Policy{}.with("0024",direct).with("0028",identities).with("0016",enabled).with("0022",false).with("0014",false).with("0076",false);
   auto sum=ProductStateSum::compile(c,2,policy);check(bool(sum));
   check(sum->terms()==(enabled?1u:2u));
   AmplitudePlan plan(c,policy);ProbabilityContraction probability(c,{},policy);
   for(unsigned k=0;k<8;++k){near(sum->amplitude(k),expected[k]);near(plan.evaluate(k),expected[k]);}
   for(unsigned mask=0;mask<8;++mask)for(unsigned pattern=0;pattern<8;++pattern)if((pattern&mask)==pattern){
    Number mass;for(unsigned k=0;k<8;++k)if((k&mask)==pattern)mass=mass+expected[k]*conjugate(expected[k]);
    near(sum->mass(mask,pattern),mass);near(Number(probability.mass(Predicate::subcube(mask,pattern))),mass);
   }
   check(!ProductStateSum::compile(c,0,policy));check(!ProductStateSum::compile(c,1,policy));
  }
 }
 auto cancelled=QuantumCircuit(3,1).appended(WalshDiagonal{{{0,1},{1,1}}});
 for(bool enabled:{false,true}){auto sum=ProductStateSum::compile(cancelled,2,optimization::Policy{}.with("0016",enabled));check(sum && sum->terms()==(enabled?0u:2u));for(unsigned k=0;k<8;++k)near(sum->amplitude(k),0);near(sum->mass(0,0),0);}
 // Equal amplitudes on one component alone are not a proportionality proof.
 auto distinct=QuantumCircuit(3).appended(Gate({0},{Number::decimal("0.6"),Number::decimal("-0.8"),Number::decimal("0.8"),Number::decimal("0.6")})).appended(WalshDiagonal{{{0,1},{1,1}}});
 for(bool enabled:{false,true}){auto sum=ProductStateSum::compile(distinct,2,optimization::Policy{}.with("0016",enabled));check(sum && sum->terms()==2);auto expected=dense(distinct);for(unsigned k=0;k<8;++k)near(sum->amplitude(k),expected[k]);}
 std::cout<<"product merge: ON/OFF term counts, cancellation, both pivots, dense amplitudes, all subcube masses and budgets passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
