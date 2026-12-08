#include "../../src/contraction/deferred/back/multi-phase/command.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("multi phase check failed");}
int main(){try{ComputeExecutor::select(ComputeBackend::cpu);
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0151",enabled);
  struct Layer {int output=1;};std::vector<Layer> layers(3);std::vector<int> state{1};auto original=state.data();unsigned phases=0,mixes=0;
  optimization::execute_phase_layers(state,layers,policy,[&](const auto&,auto& values){++phases;values[0]+=2;},[&](auto& values,int){if(mixes==1)check((values.data()==original)==enabled);++mixes;values[0]*=3;});check(state[0]==51 && phases==2 && mixes==3);
  auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
  for(unsigned l=0;l<2;++l){for(unsigned i=0;i<32;++i)circuit=circuit.appended(PhasePolynomial{{{1,Real(0.125)/32}}});for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));}
  auto plan=compile_slice_execution(circuit,0,false,policy);check(bool(plan) && plan->layer_count()==2);
  auto h=Gate::h(0).matrix();std::array<std::array<Number,2>,3> local;for(auto& pair:local)pair={h[0],h[2]};
  using std::cos;using std::sin;Number p(Complex{Real(cos(Real(0.125))),Real(sin(Real(0.125)))}),n(Complex{Real(cos(Real(0.125))),Real(-sin(Real(0.125)))});
  for(unsigned l=0;l<2;++l)for(unsigned q=0;q<3;++q){auto a=local[q][0],b=local[q][1];if(q==0){a=a*p;b=b*n;}local[q]={h[0]*a+h[1]*b,h[2]*a+h[3]*b};}
  const auto& values=plan->amplitudes();for(unsigned key=0;key<8;++key){Number expected=1;for(unsigned q=0;q<3;++q)expected=expected*local[q][(key>>q)&1];auto delta=(Number(values[key])-expected).complex();using std::abs;check(abs(delta.real)+abs(delta.imag)<std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
 }
 std::cout<<"multi phase: state reuse/fresh storage and two-layer analytic oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
