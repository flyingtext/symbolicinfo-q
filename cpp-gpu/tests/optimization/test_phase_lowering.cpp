#include "../../src/contraction/deferred/back/phase-lowering-cache/proxy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
#include <future>
#include <source_location>
using namespace carrier;
// These tests exercise the phase kernels. Survey rewrites (0182-0184) cancel H.H on
// idle wires, after which the kernels decline sparse boundaries by design.
// Pin them off so the kernels stay under test.
void check(bool b,std::source_location loc=std::source_location::current()){if(!b)throw std::runtime_error("phase lowering check failed at "+std::to_string(loc.line()));}
void near(Number a,Number b,std::source_location loc=std::source_location::current()){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(32768)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()),loc);}
int main(){try{
 struct SourceLayer {PhasePolynomial phase;std::map<Integer,Real> log_scales;std::vector<std::array<Complex,4>> output;};
 SourceLayer source;source.phase.angles[1]=0.25f;source.phase.exact_angles[2]=SymbolicReal::rational(Rational(1)/2);source.log_scales[3]=-0.125f;source.output.push_back({Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}});
 auto lowered=optimization::lower_phase_layers(std::vector<SourceLayer>{source},optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false));check(lowered->size()==1);check(lowered->front().output==source.output);check(lowered->front().spectrum.size()==3);check(lowered->front().spectrum[0].second==Complex{0.25f,0});check(lowered->front().spectrum[1].second==Complex{0.5f,0});check(lowered->front().spectrum[2].second==Complex{0,-0.125f});
 optimization::CachedPhaseLowering concurrent;std::atomic<unsigned> builds=0;
 auto produce=[&]{++builds;return optimization::lower_phase_layers(std::vector<SourceLayer>{source},optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false));};
 std::vector<std::future<optimization::LoweredLayers>> futures;for(unsigned i=0;i<4;++i)futures.push_back(std::async(std::launch::async,[&]{return concurrent.get(produce);}));
 auto shared=futures.front().get();for(unsigned i=1;i<futures.size();++i)check(futures[i].get()==shared);check(builds==1);
 ComputeExecutor::select(ComputeBackend::webgpu);
 for(bool reuse:{true,false,true})for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0011",reuse).with("0145",enabled);
  std::shared_ptr<optimization::PhaseLoweringQuery> query;
  if(enabled)query=std::make_shared<optimization::CachedPhaseLowering>();else query=std::make_shared<optimization::DirectPhaseLowering>();
  unsigned calls=0;auto producer=[&]{++calls;return std::make_shared<const std::vector<PhaseComputeLayer>>(1);};
  auto first=query->get(producer),second=query->get(producer);check(calls==(enabled?1u:2u));check((first==second)==enabled);
  optimization::CachedPhaseLowering retry;unsigned attempts=0;
  auto failing=[&]()->optimization::LoweredLayers{if(++attempts==1)throw std::runtime_error("retry");return producer();};
  bool failed=false;try{retry.get(failing);}catch(const std::runtime_error&){failed=true;}check(failed);check(bool(retry.get(failing)));check(attempts==2);
  auto c=QuantumCircuit(13);for(unsigned q=0;q<13;++q)c=c.appended(Gate::h(q));
  const Real angle=Number::decimal("0.125").real();for(unsigned i=0;i<32;++i){PhasePolynomial phase;phase.exact_angles[1]=SymbolicReal::rational(Rational(1)/256);c=c.appended(phase);}for(unsigned q=0;q<13;++q)c=c.appended(Gate::h(q));
  auto plan=compile_slice_execution(c,0,true,policy);check(plan && plan->layer_count()==1);
  using std::cos;using std::sin;Number scale=1;auto h=Gate::h(0).matrix()[0];for(unsigned q=0;q<13;++q)scale=scale*Number(2)*h*h;
  const auto oracle=[&](unsigned k){return k==0?scale*Number(Real(cos(angle))):k==1?scale*Number(Complex{0,Real(sin(angle))}):Number(0);};
  for(unsigned k:{0u,1u,2u,8191u})near(plan->evaluate(k),oracle(k));
  std::vector<Integer> keys{0,1,2,8191,0,1};auto values=plan->evaluate_many(keys);for(unsigned i=0;i<keys.size();++i)near(values[i],oracle(keys[i].convert_to<unsigned>()));
 }
 std::cout<<"phase lowering: cache identity, producer counts, retry and GPU analytic oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
