#include "../../examples/support/vrp/vrp.hpp"
#include "../../examples/support/tsp/tsp.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/common/circuit/registry.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("TSP phase check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<std::max(Real(512)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-50").real()));}
std::shared_ptr<DiagonalMixerKernel> compile(const QuantumCircuit& c,carrier::optimization::Policy p={}) {
#ifdef TSP_GPU
 return compile_slice_execution(c,0,false,p);
#else
 return compile_slice_execution(c,0,p);
#endif
}
int main(int argc,char**){try {
#ifdef TSP_GPU
 ComputeExecutor::select(ComputeBackend::cpu);
#endif
 // Independently enumerate only tiny test instances, verifying exact edge
 // factorization and validity for every assignment (including shared edge bits).
 for(std::size_t n:{std::size_t(1),std::size_t(2),std::size_t(8)}) {
  tsp::Options options;options.cities=n;boost::random::mt19937 rng(42);
  tsp::Problem problem(options,rng);
  std::vector<std::pair<std::size_t,std::size_t>> pairs;
  if(n==8)pairs={{1,6},{2,3},{4,7}};
  tsp::SwapCost model(problem.initial,pairs,[&](auto a,auto b){return problem.distance(a,b);});
  for(unsigned key=0;key<(1u<<pairs.size());++key) {
   auto tour=model.decode(problem.initial,Integer(key));check(problem.valid(tour));
   Real value=0;
   for(const auto& [mask,coefficient]:model.energies) {
    Integer bits=mask&Integer(key);bool odd=false;
    while(bits!=0){odd=!odd;bits&=bits-1;}
    value+=odd?-coefficient:coefficient;
   }
   using std::abs;
   check(abs(Real(value-problem.cost(tour)))<std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-45").real()));
  }
 }
 // Geographic pairing keeps an explicit random branch and considers only
 // eligible partners. The four-candidate bound must not become a hard cutoff.
 {
  const std::vector<std::size_t> slots{0,1,2,3,4,5};
  const std::array<int,6> distances{100,9,4,6,8,0};
  auto eligible=[](auto,auto){return true;};
  auto distance=[&](auto,auto b){return distances[b];};
  unsigned near_count=0;
  for(unsigned draw=0;draw<100;++draw) {
   const auto j=::optimization::distance_partner(slots,1,slots.size(),std::size_t(0),75,eligible,distance,[&](auto n){check(n==100);return draw;});
   check(j==1 || j==2);near_count+=j==2;
  }
  check(near_count==75);
  check(::optimization::distance_partner(slots,1,slots.size(),std::size_t(0),0,eligible,distance,[](auto)->unsigned{throw std::runtime_error("disabled bias consumed randomness");})==1);
  check(::optimization::distance_partner(slots,1,slots.size(),std::size_t(0),100,[](auto,auto b){return b!=2;},distance,[](auto){return 0;})==5);
  check(::optimization::distance_partner(slots,1,slots.size(),std::size_t(0),100,[](auto,auto){return false;},distance,[](auto){return 0;})==slots.size());
 }
 // Multi-route edge costs include each depot boundary and an empty route.
 // Equal-demand cross-route swaps preserve every load for all assignments.
 {
  vrp::Options o;o.customers=8;o.vehicles=3;o.demand_max=1;o.capacity=100;
  boost::random::mt19937 rng(7);vrp::Problem problem(o,rng);
  vrp::Solution original{{1,2,3,4},{5,6,7,8},{}};
  std::vector<std::size_t> flat{0,1,2,3,4,0,5,6,7,8,0,0};
  ::optimization::SwapCost model(flat,{{1,6},{2,4},{7,9}},[&](auto a,auto b){return problem.distance(a,b);});
  for(unsigned key=0;key<8;++key) {
   const auto decoded=model.decode(flat,Integer(key));auto routes=original;std::size_t offset=1;
   for(auto& route:routes){for(auto& customer:route)customer=decoded[offset++];++offset;}
   check(problem.valid(routes));
   for(std::size_t r=0;r<routes.size();++r)check(problem.load(routes[r])==problem.load(original[r]));
   Real value=0;
   for(const auto& [mask,coefficient]:model.energies){Integer bits=mask&Integer(key);bool odd=false;while(bits!=0){odd=!odd;bits&=bits-1;}value+=odd?-coefficient:coefficient;}
   using std::abs;check(abs(Real(value-problem.cost(routes)))<std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-45").real()));
  }
 }
 for(unsigned width:{1u,3u,4u})for(unsigned depth:{1u,4u})for(bool changed:{false,true}) {
  QuantumCircuit circuit(width);std::vector<QuantumOperation> ops;
  for(unsigned q=0;q<width;++q)ops.emplace_back(Gate::h(q));
  for(unsigned layer=0;layer<depth;++layer){
   PhasePolynomial phase;for(unsigned mask=0;mask<(1u<<width);++mask)phase.angles.emplace(mask,Real(mask+1+((changed&&layer==2)?3:0))/Real(128));
   ops.emplace_back(phase);
   for(unsigned q=0;q<width;++q)ops.emplace_back(GateLibrary::make("rx",{Integer(q)},{Real(-0.7)-Real(q)/16}));
  }
  circuit=circuit.appended_many(ops);
  SliceBoundary boundary;for(unsigned q=0;q<width;++q){boundary.inputs.push_back({Integer(q),Integer(q)});boundary.outputs.push_back({Integer(q+width),Integer(q)});}
  const auto reference=CarrierSlice::operations(boundary,ops);
  for(bool reuse:{false,true}){
   auto plan=compile(circuit,carrier::optimization::Policy{}.with("0151",reuse));check(bool(plan));
   const auto& state=plan->amplitudes();check(state.size()==(1u<<width));
   for(unsigned key=0;key<state.size();++key)near(Number(state[key]),SliceReferenceEvaluator::value(reference,0,key));
  }
  check(!compile(circuit,carrier::optimization::Policy{}.with("0101",false)));
  if(width==4 && depth==1 && !changed) {
   // Match the actual session path, including the separately compiled H prefix.
   auto prefix=Carrier::quantum(width).session();for(unsigned q=0;q<width;++q)prefix.gate("h",{Integer(q)});
   auto session=prefix.compile().session();
   for(std::size_t i=width;i<ops.size();++i)std::visit([&](const auto& op){
    using T=std::decay_t<decltype(op)>;
    if constexpr(std::is_same_v<T,Gate>)session.gate(op);
    else if constexpr(std::is_same_v<T,PhasePolynomial>)session.walsh_phase(op.angles);
   },ops[i]);
   session.end_layer();auto state=session.compile();check(bool(compile(state.circuit())));
   auto distribution=state.distribution();
   for(unsigned key=0;key<16;++key){auto z=SliceReferenceEvaluator::value(reference,0,key).complex();
    near(Number(distribution.probability(Predicate::subcube(15,key))),Number(Real(z.real*z.real+z.imag*z.imag)));
   }
  }
 }
 if(argc>1) {
  ComputeExecutor::select(ComputeBackend::gpu);
  std::cout<<"adapter="<<ComputeExecutor::initialize()<<'\n';
  QuantumCircuit circuit(4);for(unsigned q=0;q<4;++q)circuit=circuit.appended(Gate::h(q));
  PhasePolynomial phase;for(unsigned mask=0;mask<16;++mask)phase.angles.emplace(mask,Real(mask+1)/128);
  for(unsigned layer=0;layer<4;++layer){circuit=circuit.appended(phase);for(unsigned q=0;q<4;++q)circuit=circuit.appended(GateLibrary::make("rx",{Integer(q)},{Real(-0.7)}));}
  auto off=compile(circuit,carrier::optimization::Policy{}.with("0151",false));auto on=compile(circuit);
  auto before=ComputeExecutor::statistics();const auto a=off->amplitudes();auto middle=ComputeExecutor::statistics();const auto b=on->amplitudes();auto after=ComputeExecutor::statistics();
  for(unsigned k=0;k<16;++k)near(Number(a[k]),Number(b[k]));
  check(after.dispatches-middle.dispatches < middle.dispatches-before.dispatches);
  ComputeExecutor::select(ComputeBackend::cpu);auto cpu=compile(circuit);for(unsigned k=0;k<16;++k)near(Number(b[k]),Number(cpu->amplitudes()[k]));
  std::cout<<"GPU repeated spectrum dispatches="<<after.dispatches-middle.dispatches<<" reference="<<middle.dispatches-before.dispatches<<'\n';
 }
 // Complete product mixing is mandatory for the small-program exception.
 QuantumCircuit partial(4);partial=partial.appended(Gate::h(0)).appended(PhasePolynomial{{{1,Real(0.2)}}}).appended(Gate::h(0));
 check(!compile(partial));
 check(!compile(QuantumCircuit(4)));
 std::cout<<"TSP phase: complete amplitudes, global phase, changed parameters, OFF and incomplete mixer passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
