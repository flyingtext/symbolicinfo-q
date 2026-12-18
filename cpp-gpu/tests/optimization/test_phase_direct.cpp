#include "../../src/representation/deferred/middle/monomial-boundary-lowering/strategy.hpp"
#include "../../src/representation/deferred/middle/walsh-character/strategy.hpp"
#include <barrier>
#include <thread>
#include "../../src/contraction/individual/back/amplitude-query-reuse/proxy.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "../../src/representation/deferred/front/auto-diagonal/strategy.hpp"
#include "../../src/contraction/individual/back/cpu-points/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
using namespace carrier;
// These tests exercise the phase kernels. Survey rewrites (0182-0184) cancel H.H on
// idle wires, after which the kernels decline sparse boundaries by design.
// Pin them off so the kernels stay under test.
void check(bool b){if(!b)throw std::runtime_error("phase direct check failed");}
void near(Number a,Number b){using std::abs;auto delta=(a-b).complex();check(abs(delta.real)+abs(delta.imag)<std::max(Real(8192)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 for(bool numeric_bits:{true,false,true})for(bool reuse:{true,false,true}) {
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0024",numeric_bits).with("0011",reuse);
  auto exact_circuit=QuantumCircuit(3);
  for(unsigned q=0;q<3;++q)exact_circuit=exact_circuit.appended(Gate::h(q,policy));
  PhasePolynomial exact_phase;exact_phase.exact_angles.emplace(1,SymbolicReal::rational(Rational(1)/256));
  for(unsigned i=0;i<32;++i)exact_circuit=exact_circuit.appended(exact_phase);
  for(unsigned q=0;q<3;++q)exact_circuit=exact_circuit.appended(Gate::h(q,policy));
  auto exact_plan=compile_slice_execution(exact_circuit,0,false,policy);check(bool(exact_plan));
  using std::cos;using std::sin;
  for(unsigned key=0;key<8;++key) {
   const Number expected=key==0?Number(Real(cos(Real(0.125)))):key==1?Number(Complex{0,Real(sin(Real(0.125)))}):Number(0);
   near(exact_plan->evaluate(Integer(key)),expected);
  }
 }

 for(bool on:{false,true}) {auto layout=optimization::point_traversal(optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0118",on)).execute({3,0,3,7,1});check(layout.group_width==(on?4:1));check(layout.outputs.size()==(on?4:5));check(layout.mapping[2]==(on?0:2));}
 auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));circuit=circuit.appended(Gate::cx(0,1));
 for(unsigned i=0;i<32;++i)circuit=circuit.appended(PhasePolynomial{{{2,Real(0.125)/32}}});circuit=circuit.appended(Gate::cx(0,1));for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
 using std::sin;using std::cos;auto h=Gate::h(0).matrix()[0];Number scale=1;for(unsigned q=0;q<3;++q)scale=scale*Number(2)*h*h;
 auto expected=[&](unsigned key){return key==0?scale*Number(Real(cos(Real(0.125)))):key==3?scale*Number(Complex{0,Real(sin(Real(0.125)))}):Number(0);};
 for(bool notifications:{false,true}) for(auto backend:{ComputeBackend::cpu,ComputeBackend::webgpu}) for(bool owner:{false,true}) for(bool points:{false,true}) for(bool product_table:{false,true}) for(bool enabled:{false,true}){
  ComputeExecutor::select(backend);
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0053",notifications).with("0101",enabled).with("0015",false).with("0121",false).with("0144",product_table).with("0118",points).with("0119",false).with("0168",owner);
  auto plan=compile_slice_execution(circuit,0,true,policy);check(bool(plan)==enabled);
  AmplitudePlan general(circuit,policy);
  for(unsigned key=0;key<8;++key){near(general.evaluate(key),expected(key));if(plan)near(plan->evaluate(key),expected(key));}
  if(plan){std::vector<Integer> keys{3,0,7,3,1,2,4,6,5,0};auto values=plan->evaluate_many(keys);for(unsigned i=0;i<keys.size();++i)near(values[i],expected(keys[i].convert_to<unsigned>()));}
 }
 {
  const char* old=std::getenv("CARRIER_PHASE_BLOCK_QUBITS");const std::optional<std::string> saved=old?std::optional<std::string>(old):std::nullopt;
  setenv("CARRIER_PHASE_BLOCK_QUBITS","1",1);ComputeExecutor::select(ComputeBackend::webgpu);
  for(bool direct:{true,false,true})for(bool enabled:{true,false,true})for(bool hoist:{false,true}){
   auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0024",direct).with("0125",enabled).with("0128",hoist).with("0129",false);
   auto plan=compile_slice_execution(circuit,0,true,policy);check(bool(plan));
   const auto before=ComputeExecutor::statistics();const std::vector<Integer> keys{3,0,7,3,1,2,4,6,5,0};
   auto values=plan->evaluate_many(keys);const auto after=ComputeExecutor::statistics();
   for(unsigned k=0;k<keys.size();++k)near(values[k],expected(keys[k].convert_to<unsigned>()));
   check(after.phase_stream_blocks-before.phase_stream_blocks==(enabled?4u:0u));
   if(!enabled)check(after.dispatches==before.dispatches);
  }
  if(saved)setenv("CARRIER_PHASE_BLOCK_QUBITS",saved->c_str(),1);else unsetenv("CARRIER_PHASE_BLOCK_QUBITS");
 }
 check(!compile_slice_execution(QuantumCircuit(3)));
 {
  auto offdiag=Gate::h(0);
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0150",true);
  check(!optimization::diagonal_log(policy).execute(offdiag));
  auto diagonal=Gate({0},{Number(Complex{0,1}),0,0,1});
  auto circuit=QuantumCircuit(1).appended(Gate::h(0));for(unsigned i=0;i<33;++i)circuit=circuit.appended(diagonal);circuit=circuit.appended(Gate::h(0));
  Number power=Number(Complex{0,1});auto h=Gate::h(0).matrix()[0];
  for(bool enabled:{false,true}){auto selected=policy.with("0150",enabled).with("0015",false);auto direct=compile_slice_execution(circuit,0,true,selected);check(bool(direct)==enabled);if(direct){near(direct->evaluate(0),h*h*(power+Number(1)));near(direct->evaluate(1),h*h*(power-Number(1)));}AmplitudePlan plan(circuit,selected);near(plan.evaluate(0),h*h*(power+Number(1)));near(plan.evaluate(1),h*h*(power-Number(1)));}
 }
 {
  const Real magnitude=Real(1)+Real(2)*std::numeric_limits<Real>::epsilon();
  std::vector<Number> matrix(16);matrix[0]=Number(magnitude);matrix[5]=Number(Complex{0,1});matrix[10]=-1;matrix[15]=Number(Complex{0,-1});
  auto gate=Gate({0,1},matrix);auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0150",true);
  struct Layer {PhasePolynomial phase;std::map<Integer,Real> log_scales;};
  std::vector<Integer> rows{Integer(1)<<65,(Integer(1)<<130)|(Integer(1)<<65)};
  Layer layer;check(optimization::lower_diagonal(gate,layer,rows,policy));check(!layer.log_scales.empty());
  check(layer.phase.angles.contains(Integer(1)<<130));
  for(unsigned assignment=0;assignment<4;++assignment){
   Integer key=0;if(assignment&1)key|=Integer(1)<<65;if(((assignment>>1)^(assignment&1))&1)key|=Integer(1)<<130;
   auto sign=[&](const Integer& mask){Integer bits=mask&key;unsigned parity=0;while(bits!=0){bits&=bits-1;parity^=1;}return parity?Real(-1):Real(1);};
   Real angle=0,scale=0;for(const auto& [mask,value]:layer.phase.angles)angle+=sign(mask)*value;for(const auto& [mask,value]:layer.log_scales)scale+=sign(mask)*value;
   using std::exp;using std::sin;using std::cos;auto amplitude=Real(exp(scale));near(Number(Complex{Real(amplitude*cos(angle)),Real(amplitude*sin(angle))}),matrix[assignment*5]);
  }
  Layer declined;check(!optimization::lower_diagonal(gate,declined,rows,policy.with("0150",false)));check(declined.phase.angles.empty() && declined.log_scales.empty());
 }
 for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0021",enabled);
  optimization::AmplitudeQueryCache<int> cache;unsigned builds=0;
  auto factory=[&]{++builds;return std::make_shared<int>(7);};
  auto a=cache.get(policy,factory),b=cache.get(policy,factory);check((a==b)==enabled);check(builds==(enabled?1:2));
  auto session=Carrier::quantum(3).with_optimizations(policy).session();session.gate("h",{0});session.gate("cx",{0,1});auto state=session.compile();
  std::vector<Integer> keys{3,0,7,3,1,0};auto values=state.amplitudes(keys);auto h=Gate::h(0).matrix()[0];
  for(unsigned i=0;i<keys.size();++i)near(values[i],(keys[i]==0 || keys[i]==3)?h:Number(0));
  auto changed=state.session();changed.gate("x",{2});auto next=changed.compile();near(next.amplitude(7),h);near(state.amplitude(7),Number(0));
  check(state.amplitudes({}).empty());bool failed=false;try{state.amplitudes({0,8});}catch(const std::out_of_range&){failed=true;}check(failed);
 }
 for(bool enabled:{false,true}) {
  optimization::AmplitudeQueryCache<int> cache;auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0021",enabled);
  bool failed=false;try{cache.get(policy,[]()->std::shared_ptr<int>{throw std::runtime_error("plan failure");});}catch(const std::runtime_error&){failed=true;}check(failed);
  std::array<std::shared_ptr<int>,4> values;std::array<std::thread,4> workers;std::barrier rendezvous(4);std::atomic<unsigned> builds=0;
  for(unsigned i=0;i<4;++i)workers[i]=std::thread([&,i]{values[i]=cache.get(policy,[&]{++builds;rendezvous.arrive_and_wait();return std::make_shared<int>(17);});});
  for(auto& worker:workers)worker.join();check(builds==4);
  for(unsigned i=0;i<4;++i){check(*values[i]==17);if(i)check((values[i]==values[0])==enabled);}
  auto again=cache.get(policy,[&]{++builds;return std::make_shared<int>(17);});check(builds==(enabled?4:5));check((again==values[0])==enabled);
 }
 for(bool direct:{true,false,true}) for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0074",enabled).with("0024",direct);
  std::vector<Integer> wires{20,40,80};std::map<Integer,Number> coefficients{{3,2},{7,Number(Complex{0,1})}};
  auto split=optimization::walsh_character(policy).execute({coefficients,wires,policy});check(bool(split)==enabled);if(split){check(split->factors.size()==2);check(split->residual.at(0)==Number(2));check(split->residual.at(4)==Number(Complex{0,1}));}
  auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));circuit=circuit.appended(WalshDiagonal{coefficients});
  auto graph=FactorGraph::ket_open(circuit,policy);auto h=Gate::h(0).matrix()[0];
  for(unsigned key=0;key<8;++key){auto sign=[](unsigned n){return std::popcount(n)%2?-1:1;};auto expected=h*h*h*(Number(2*sign(key&3))+Number(Complex{0,Real(sign(key&7))}));auto result=FactorContraction(graph).with_observations(graph.observations({Predicate::subcube(7,key)})).contracted().result();near(result,expected);}
 }
 for(bool enabled:{false,true}) {
  // Inspect primitive boundary lowering without optional region fusion.
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0012",enabled).with("0076",false).with("0074",false).with("0178",false);
  auto cx=Gate::cx(0,1);auto z=Gate::z(1);auto swap=Gate::swap(0,1);
  check(optimization::gate_boundary(policy).execute({2,cx.matrix()}).size()==(enabled?1:2));
  check(optimization::gate_boundary(policy).execute({1,z.matrix()}).size()==(enabled?0:1));
  check(optimization::gate_boundary(policy).execute({2,swap.matrix()}).size()==2);
  auto circuit=QuantumCircuit(2).appended(Gate::h(0)).appended(cx).appended(z);auto graph=FactorGraph::ket_open(circuit,policy);
  check(graph.factors().back().variables.size()==(enabled?1:2));check(graph.factors()[graph.factors().size()-2].variables.size()==(enabled?3:4));
  for(unsigned key=0;key<4;++key){auto h=Gate::h(0).matrix()[0];auto expected=key==0?h:key==3?-h:Number(0);near(FactorContraction(graph).with_observations(graph.observations({Predicate::subcube(3,key)})).contracted().result(),expected);}
 }
 std::cout<<"phase direct: ON specialized/OFF general amplitudes, closed parity frame and duplicate batches passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
