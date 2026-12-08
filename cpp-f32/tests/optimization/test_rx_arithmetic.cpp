#include "../../src/contraction/deferred/back/rx-arithmetic/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("RX arithmetic check failed at "+std::to_string(l.line()));}
Complex mul(Complex a,Complex b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex add(Complex a,Complex b){return {Real(a.real+b.real),Real(a.imag+b.imag)};}
void near(Complex a,Complex b){using std::abs;check(abs(a.real-b.real)+abs(a.imag-b.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 const Real c=Number::decimal("0.6").real(),s=Number::decimal("0.8").real();const std::array<Complex,4> matrix{Complex{c,0},Complex{0,s},Complex{0,s},Complex{c,0}};
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0112",enabled);auto kernel=optimization::rx_kernel(policy);check(kernel.accepts(matrix)==enabled);
  for(unsigned cell=0;cell<4;++cell){auto other=matrix;other[cell].real+=Number::decimal("0.01").real();check(!kernel.accepts(other));}
  Complex a{2,-3},b{-5,7};auto x=add(mul(matrix[0],a),mul(matrix[1],b)),y=add(mul(matrix[2],a),mul(matrix[3],b));if(kernel.accepts(matrix)){kernel.apply(matrix,a,b);near(a,x);near(b,y);}
  auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));const Real angle=Number::decimal("0.125").real();for(unsigned i=0;i<32;++i)circuit=circuit.appended(PhasePolynomial{{{1,Real(angle/32)}}});
  for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate({q},{Number(matrix[0]),Number(matrix[1]),Number(matrix[2]),Number(matrix[3])}));
  auto plan=compile_slice_execution(circuit,0,policy);check(bool(plan));const auto& result=plan->amplitudes();using std::sin;using std::cos;
  for(unsigned key=0;key<8;++key){Complex expected{1,0};const auto h=Gate::h(0).matrix()[0].complex();for(unsigned q=0;q<3;++q){const auto row=((key>>q)&1)*2;const auto lo=q==0?mul(h,Complex{Real(cos(angle)),Real(sin(angle))}):h;const auto hi=q==0?mul(h,Complex{Real(cos(angle)),Real(-sin(angle))}):h;expected=mul(expected,add(mul(matrix[row],lo),mul(matrix[row+1],hi)));}near(result[key],expected);}
 }

 std::cout<<"RX arithmetic: exact classification, complex matrix oracle and policy execution passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
