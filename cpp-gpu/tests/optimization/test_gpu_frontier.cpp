#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/sampling/distribution/back/shot_random.hpp"
#include <future>
#include <chrono>
#include <iostream>
using namespace carrier;
void check(bool value){if(!value)throw std::runtime_error("GPU frontier regression");}
QuantumCircuit circuit(unsigned qubits,bool wide) {
 auto source=QuantumCircuit(qubits);for(unsigned q=0;q<qubits;++q)source=source.appended(Gate::h(q));
 PhasePolynomial phase;
 if(wide){for(unsigned a=0;a<8;++a)for(unsigned b=8;b<qubits;++b)phase.angles[(Integer(1)<<a)|(Integer(1)<<b)]=Real(a+b+1)/100;}
 else for(unsigned q=1;q<qubits;++q)phase.angles[(Integer(1)<<q)|1]=Real(q+1)/100;
 source=source.appended(phase);
 for(unsigned q=0;q<qubits;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{Real(0.37)}));
 return source;
}
std::vector<Integer> reference(const ChainPhasePlan& plan,const std::vector<optimization::ShotSeed>& seeds,bool indexed) {
 ShotRandomBatch random;random.reset(seeds,indexed);
 return plan.sample_batch(seeds.size(),[&](std::size_t i,std::size_t,const Real& p){return p!=1 && (p==0 || random.uniform(i)>=p);});
}
int main(){try{
 ComputeExecutor::select(ComputeBackend::gpu);
 unsetenv("CARRIER_GPU_FRONTIER");
 {
  const auto source=circuit(20,true);auto plan=ChainPhasePlan::compile(source);check(bool(plan));
  check(ComputeExecutor::statistics().frontier_plan_builds==0);
  check(plan->gpu_batch_capacity(32767)==0 && plan->gpu_batch_capacity(32768)>0);
  const auto distribution=ContractionEngine(optimization::Policy{}.with("0059",true)).distribution(source);
  // Stop after the first CPU callback and first GPU wave. This exercises cold
  // routing through the real sampler without calculating all 32K shots.
  struct Stop {};
  auto prefix=[&](ComputeBackend backend) {
   ComputeExecutor::select(backend);ConditionalSampler sampler(distribution,42);std::vector<Integer> keys;
   try {sampler.sample(32769,[&](const Integer&,const Integer& key){keys.push_back(key);if(keys.size()==257)throw Stop{};});}
   catch(const Stop&) {}return keys;
  };
  const auto actual=prefix(ComputeBackend::gpu);check(ComputeExecutor::statistics().frontier_batches>0);
  check(actual==prefix(ComputeBackend::cpu));ComputeExecutor::select(ComputeBackend::gpu);
 }
 for(bool wide:{false,true}) {
  const auto source=circuit(wide?20:70,wide);auto plan=ChainPhasePlan::compile(source);check(plan && plan->uses_vertex_frontier());
  std::vector<optimization::ShotSeed> seeds(128);
  for(unsigned i=1;i<seeds.size();++i)seeds[i]={i*7411u,19u,i+17u,87u};
  for(bool indexed:{false,true}){
   const auto start=std::chrono::steady_clock::now();
   const auto expected=reference(*plan,seeds,indexed);
   const auto middle=std::chrono::steady_clock::now();
   const auto first=plan->sample_gpu(seeds,indexed);
   const auto finish=std::chrono::steady_clock::now();
   std::cout<<"frontier wide="<<wide<<" indexed="<<indexed<<" cpu_s="<<std::chrono::duration<double>(middle-start).count()<<" gpu_s="<<std::chrono::duration<double>(finish-middle).count()<<'\n';check(bool(first));
   if(*first!=expected){for(std::size_t i=0;i<seeds.size();++i)if((*first)[i]!=expected[i])std::cerr<<"key mismatch wide="<<wide<<" indexed="<<indexed<<" shot="<<i<<'\n';throw std::runtime_error("CPU/GPU frontier keys differ");}
   check(plan->sample_gpu(seeds,indexed)==first);
   const auto builds=ComputeExecutor::statistics().frontier_plan_builds;
   auto equivalent=ChainPhasePlan::compile(source);check(equivalent->sample_gpu(seeds,indexed)==first);
   check(ComputeExecutor::statistics().frontier_plan_builds==builds);
  }
  std::vector<std::future<void>> concurrent;
  for(unsigned worker=0;worker<4;++worker)concurrent.push_back(std::async(std::launch::async,[&,worker]{
   auto input=seeds;for(auto& seed:input)seed[2]+=worker*191;
   const auto expected=reference(*plan,input,true);
   const auto actual=plan->sample_gpu(input,true);check(actual && *actual==expected);
  }));for(auto& task:concurrent)task.get();
  const auto policy=optimization::Policy{}.with("0059",true);
  const auto distribution=ContractionEngine(policy).distribution(source);
  ComputeExecutor::select(ComputeBackend::cpu);ConditionalSampler cpu(distribution,(Integer(1)<<100)+37);
  const auto expected=cpu.sample(257).counts;
  setenv("CARRIER_GPU_FRONTIER","1",1);ComputeExecutor::select(ComputeBackend::gpu);
  ConditionalSampler gpu(distribution,(Integer(1)<<100)+37);check(gpu.sample(257).counts==expected);
 }
 std::vector<std::future<void>> requests;
 for(unsigned worker=0;worker<8;++worker)requests.push_back(std::async(std::launch::async,[worker]{
  std::vector<Real> input(64*4);
  for(std::size_t i=0;i<64;++i){input[i*4]=Real(worker+1)/10;input[i*4+2]=Real(i)/100;}
  for(unsigned repeat=0;repeat<8;++repeat){
   const auto result=ComputeExecutor::conditional_pairs(input,4,false);check(result && result->size()==64);
   for(std::size_t i=0;i<64;++i){
    const Real a=input[i*4],b=input[i*4+2],low=(a+b)*(a+b),high=(a-b)*(a-b);
    check((*result)[i][0]<=low && low<=(*result)[i][1]);check((*result)[i][2]<=high && high<=(*result)[i][3]);
   }
  }
 }));for(auto& request:requests)request.get();
 {
  const char* previous=std::getenv("CARRIER_WORKSPACE_MIB");
  const std::optional<std::string> saved=previous?std::optional<std::string>(previous):std::nullopt;
  setenv("CARRIER_WORKSPACE_MIB","1",1);
  std::vector<optimization::ShotSeed> seeds(256,{1,2,3,4});
  auto large=ChainPhasePlan::compile(circuit(20,true));check(!large->sample_gpu(seeds,true));
  check(ComputeExecutor::statistics().frontier_idle_bytes==0 && WorkspaceBudget::reserved_bytes()==0);
  seeds.resize(8);auto small=ChainPhasePlan::compile(circuit(70,false));check(bool(small->sample_gpu(seeds,true)));
  const auto idle=ComputeExecutor::statistics().frontier_idle_bytes;
  check(idle>0 && idle<=1024*1024/8 && WorkspaceBudget::reserved_bytes()==idle);
  if(saved)setenv("CARRIER_WORKSPACE_MIB",saved->c_str(),1);else unsetenv("CARRIER_WORKSPACE_MIB");
 }
 const auto stats=ComputeExecutor::statistics();check(stats.frontier_batches>=16 && stats.frontier_plan_hits>0 && stats.frontier_buffer_hits>0);
 std::cout<<"GPU resident frontier: RNG modes, >64-bit keys, concurrent request ownership and sampler routing passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
