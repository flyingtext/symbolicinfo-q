#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "../../src/representation/deferred/front/parity-phase-batch/command.hpp"
#include <complex>
#include <chrono>
#include <fstream>
#include <iostream>
#include <regex>
#include <source_location>
using namespace carrier;
using C=std::complex<double>;
void check(bool b,std::source_location loc=std::source_location::current()){if(!b)throw std::runtime_error("phase frontend check failed at line "+std::to_string(loc.line()));}
double real(const Real& v){return static_cast<double>(v);}
std::vector<C> oracle(unsigned n,const std::vector<SessionOperation>& ops){
 std::vector<C> state(1u<<n);state[0]=1;
 for(const auto& op:ops){
  std::optional<Gate> temporary;const Gate* gate=std::get_if<Gate>(&op);
  if(const auto* cx=std::get_if<DeferredCX>(&op)){temporary=Gate::cx(cx->control,cx->target);gate=&*temporary;}
  if(gate){auto next=std::vector<C>(state.size());auto dim=1u<<gate->targets().size();
   for(unsigned x=0;x<state.size();++x){unsigned col=0,base=x;for(unsigned j=0;j<gate->targets().size();++j){auto q=detail::index(gate->targets()[j]);col|=((x>>q)&1)<<j;base&=~(1u<<q);}
    for(unsigned r=0;r<dim;++r){unsigned y=base;for(unsigned j=0;j<gate->targets().size();++j)y|=((r>>j)&1)<<detail::index(gate->targets()[j]);auto z=gate->matrix()[r*dim+col].complex();next[y]+=C(real(z.real),real(z.imag))*state[x];}}
   state=std::move(next);
  }else if(const auto* p=std::get_if<PhasePolynomial>(&op)){
   for(unsigned x=0;x<state.size();++x){double angle=0;for(const auto& [m,a]:p->angles)angle+=(std::popcount(x&detail::index(m))%2?-1:1)*real(a);for(const auto& [m,a]:p->exact_angles)angle+=(std::popcount(x&detail::index(m))%2?-1:1)*real(a.evaluate());state[x]*=std::exp(C(0,angle));}
  }else if(const auto* filter=std::get_if<QuantumFilter>(&op))for(unsigned x=0;x<state.size();++x)if(!filter->event.matches(Integer(x)))state[x]=0;
 }
 return state;
}
void compare(const std::vector<C>& a,const std::vector<C>& b){check(a.size()==b.size());for(unsigned i=0;i<a.size();++i)check(std::abs(a[i]-b[i])<2e-5);}
void tests(){
 for(bool on:{false,true}){
  auto p=optimization::Policy{}.with("0173",on);
  for(auto name:{"rz","rzz","p","u1","phase","cp","cu1","cphase","crz","gphase"}){
   std::string s=name;unsigned arity=s=="gphase"?0:(s=="rzz"||s=="cp"||s=="cu1"||s=="cphase"||s=="crz")?2:1;
   std::vector<Integer> q;for(unsigned i=0;i<arity;++i)q.push_back(i);
   auto result=GateLibrary::deferred(name,q,{Real(0.125)},p);check(std::holds_alternative<PhasePolynomial>(result));
   auto off=GateLibrary::deferred(name,q,{Real(0.125)},p.with("0173",false));check(result==off);
   bool failed=false;try{GateLibrary::deferred(name,q,{},p);}catch(const std::invalid_argument&){failed=true;}check(failed);
  }
  for(auto q:{std::vector<Integer>{-1},std::vector<Integer>{0,0}}){bool failed=false;try{GateLibrary::deferred(q.size()==1?"rz":"rzz",q,{Real(1)},p);}catch(const std::invalid_argument&){failed=true;}check(failed);}
 }
 for(bool on:{false,true}){
  bool failed=false;try{GateLibrary::deferred("rz",{0},{std::numeric_limits<Real>::infinity()},optimization::Policy{}.with("0173",on));}catch(const std::exception&){failed=true;}check(failed);
  optimization::DensePhaseCoefficients c;c.configure(10,optimization::Policy{}.with("0175",on));
  for(unsigned i=1;i<1024;++i)c.add(Integer(i),Real(i));check(c.dense()==on);c.add(1023,Real(-1023));
  std::vector<Complex> values(1024);c.add_spectrum(values);for(unsigned i=1;i<1023;++i)check(values[i].real==Real(i));check(values[1023].real==0);
  optimization::DensePhaseCoefficients high;high.configure(131,{});high.add(Integer(1)<<130,Real(2));check(!high.dense());unsigned count=0;high.each([&](const Integer& m,const Real& a){check(m==(Integer(1)<<130)&&a==2);++count;});check(count==1);
 }
 for(unsigned flags=0;flags<8;++flags)for(unsigned scenario=0;scenario<4;++scenario){
  auto policy=optimization::Policy{}.with("0173",flags&1).with("0174",flags&2).with("0175",flags&4);
  auto session=Carrier::quantum(6).with_optimizations(policy).session();for(unsigned q=0;q<6;++q)session.gate("h",{q});
  for(unsigned mask=1;mask<64;++mask){unsigned t=std::bit_width(mask)-1;for(unsigned q=0;q<t;++q)if((mask>>q)&1)session.gate("cx",{q,t});session.gate("rz",{t},{Real(mask)/Real(512)});for(unsigned q=0;q<t;++q)if((mask>>q)&1)session.gate("cx",{q,t});}
  if(scenario==1){session.gate("cx",{0,1});session.gate("rz",{1},{Real(0.25)});session.end_layer();session.gate("rx",{1},{Real(0.5)});}
  if(scenario==3){session.gate(Gate::phase(0,Real(0.125)));session.gate("rz",{0},{Real(0.25)});}
  if(scenario==2){session.symbolic_walsh_phase({{3,SymbolicReal::rational(Rational(1)/8)}});session.filter(Predicate::parity(3));}
  for(unsigned q=0;q<6;++q)session.gate("rx",{q},{Real(-1.5)});
  auto pending=session.pending();auto lowered=optimization::ParityPhaseBatch::execute(pending,6,policy);compare(oracle(6,pending),oracle(6,lowered));
  if(flags&2)check(lowered.size()<pending.size());
  auto result=session.compile();auto expected=oracle(6,pending);
  if(scenario==0 || scenario==3){
#ifdef PHASE_GPU
   auto plan=compile_slice_execution(result.circuit(),0,false,policy);
#else
   auto plan=compile_slice_execution(result.circuit(),0,policy);
#endif
   check(bool(plan));const auto& values=plan->amplitudes();std::vector<C> actual;for(auto a:values)actual.emplace_back(real(a.real),real(a.imag));compare(expected,actual);
  } else {for(unsigned key:{0u,7u,63u}){auto z=result.amplitude(key).complex();check(std::abs(C(real(z.real),real(z.imag))-expected[key])<2e-5);}}
 }
 // A residual permutation across bit 130 is retained; invalid canceled CX never disappears.
 auto p=optimization::Policy{};
 auto high=optimization::ParityPhaseBatch::execute({DeferredCX{0,130},PhasePolynomial{{{Integer(1)<<130,Real(1)}}}},131,p);
 check(high.size()==2);check(std::get<PhasePolynomial>(high[0]).angles.count((Integer(1)<<130)|1));check(std::holds_alternative<Gate>(high[1]));
 bool failed=false;try{optimization::ParityPhaseBatch::execute({DeferredCX{0,6},DeferredCX{0,6}},6,p);}catch(const std::out_of_range&){failed=true;}check(failed);
 std::cout<<"phase frontend tests passed\n";
}
void benchmark(const char* path,unsigned flags){
 auto policy=optimization::Policy{}.with("0173",flags&1).with("0174",flags&2).with("0175",flags&4);
 std::ifstream file(path);if(!file)throw std::runtime_error("cannot open QASM");std::string line;unsigned n=0;
 struct Op{std::string name;std::vector<Integer> q;std::vector<Real> p;};std::vector<Op> ops;
 std::regex reg("qreg q\\[([0-9]+)\\];"),gate("(h|cx|rz|rx)(?:\\(([^)]+)\\))? (.*);"),target("q\\[([0-9]+)\\]");
 while(std::getline(file,line)){std::smatch m;if(std::regex_match(line,m,reg)){n=std::stoul(m[1]);continue;}if(!std::regex_match(line,m,gate))continue;Op op;op.name=m[1];if(m[2].matched)op.p.push_back(Number::decimal(m[2]).real());std::string qs=m[3];for(auto i=std::sregex_iterator(qs.begin(),qs.end(),target);i!=std::sregex_iterator();++i)op.q.emplace_back(std::stoul((*i)[1]));ops.push_back(std::move(op));}
 auto now=[] {return std::chrono::steady_clock::now();};auto elapsed=[](auto a,auto b){return std::chrono::duration<double>(b-a).count();};
 auto start=now();auto session=Carrier::quantum(n).with_optimizations(policy).session();for(const auto& op:ops)session.gate(op.name,op.q,op.p);auto enqueued=now();
 auto result=session.compile();auto compiled=now();
#ifdef PHASE_GPU
 auto plan=compile_slice_execution(result.circuit(),0,false,policy);
#else
 auto plan=compile_slice_execution(result.circuit(),0,policy);
#endif
 auto planned=now();check(bool(plan));auto value=plan->evaluate(0).complex();auto done=now();
 std::cout<<"qubits="<<n<<" flags="<<flags<<" enqueue="<<elapsed(start,enqueued)<<" compile="<<elapsed(enqueued,compiled)<<" plan="<<elapsed(compiled,planned)<<" first="<<elapsed(planned,done)<<" total="<<elapsed(start,done)<<" operations="<<result.circuit().operations().size()<<" amplitude="<<real(value.real)<<","<<real(value.imag)<<std::endl;
}
int main(int argc,char** argv){try{
#ifdef PHASE_GPU
 ComputeExecutor::select((argc==2 || argc==4)?ComputeBackend::gpu:ComputeBackend::cpu);
#endif
if(argc>=3)benchmark(argv[1],std::stoul(argv[2]));else {tests();
#ifdef PHASE_GPU
 if(argc==2){check(ComputeExecutor::statistics().dispatches>0);std::cout<<"GPU dispatches="<<ComputeExecutor::statistics().dispatches<<"\n";}
#endif
 }}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
