#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include <future>
#include <barrier>
#include "carrier/common/execution/execution_cost_profile.hpp"
#include "../../src/contraction/distribution/back/conditional-gpu/coalescer.hpp"
#include <future>
#include <barrier>
#include "carrier/common/execution/execution_cost_profile.hpp"
#include <iostream>
#include <thread>
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include "carrier/sampling/distribution/back/shot_random.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <iostream>
#include <cstdio>
#include "carrier/common/numeric/storage_size.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/representation/deferred/front/circuit_slice_front.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
using namespace carrier;
void check(bool ok){if(!ok)throw std::runtime_error("scan follow-up regression");}
Real uniform_reference(ShotRandom& random){
#ifdef CARRIER_SCAN_EXACT
 Integer bits=0;for(unsigned i=0;i<10;++i){bits<<=32;bits+=random();}return Real(bits)/Real(Integer(1)<<320);
#else
 return Real(random()>>8)*0x1p-24f;
#endif
}
void coalescer_regression(){
 carrier::optimization::ConditionalGpuCoalescer queue;
 for(int iteration=0;iteration<30;++iteration){
 std::barrier start(16);std::vector<std::future<void>> jobs;
 for(int worker=0;worker<16;++worker)jobs.push_back(std::async(std::launch::async,[&,worker]{
  start.arrive_and_wait();std::vector<carrier::Real> values(4*(worker+1),carrier::Real(worker+1));
  auto result=queue.execute(values,4,false,[](auto& input,auto width,bool){
   std::this_thread::yield();std::vector<std::array<carrier::Real,4>> output(input.size()/width);
   for(std::size_t i=0;i<output.size();++i)for(int j=0;j<4;++j)output[i][j]=input[i*width+j];return output;
  });
  if(result.size()!=std::size_t(worker+1))throw std::runtime_error("size");
  for(auto row:result)for(auto value:row)if(value!=worker+1)throw std::runtime_error("value");
 }));for(auto& job:jobs)job.get();
 }
 bool failed=false;try{std::vector<carrier::Real> v(4);queue.execute(v,4,false,[](auto&,auto,bool)->std::vector<std::array<carrier::Real,4>>{throw std::runtime_error("expected");});}catch(const std::runtime_error&){failed=true;}
 if(!failed)throw std::runtime_error("coalescer must forward failure");
 std::vector<carrier::Real> v(4);auto result=queue.execute(v,4,false,[](auto&,auto,bool){return std::vector<std::array<carrier::Real,4>>(1);});
 if(result.size()!=1)throw std::runtime_error("coalescer regression");std::cout<<"coalescer concurrent ownership and retry passed\n";
}

int main(){try{
 {
  const auto original=QuantumCircuit(2,1).appended(Gate::h(0)).end_layer();
  const auto replaced=original.with_operations({Gate::x(1)});
  check(original.operations().size()==1 && original.layer_ends().size()==1);
  check(replaced.basis()==1 && replaced.operations().size()==1 && replaced.layer_ends().empty());
  bool rejected=false;try{(void)original.with_operations({Gate::h(2)});}catch(const std::out_of_range&){rejected=true;}check(rejected);
 }
 {
  std::vector<AdaptiveFactor> factors;std::vector<Integer> outputs;
  for(unsigned q=0;q<7;++q){outputs.push_back(q);factors.emplace_back(Factor{{Integer(q)},{{0,1},{1,1}}});}
  ConditionalPlanCache cache(std::move(factors),outputs);
  for(unsigned mask=0;mask<64;++mask)(void)cache.mass(mask,0);
  check(cache.mass(0,0)==Number(128));
  (void)cache.mass(64,0);const auto compiled=cache.stats().plans;
  check(cache.mass(0,0)==Number(128) && cache.stats().plans==compiled);
 }

 // Compare an unnormalized entangled initial state and two phase layers
 // with an independently contracted closed Born graph for every assignment.
 {
  TensorTrain initial({TensorTrain::DenseCore{1,2,{Number(2),Number(0),Number(0),Number(1)}},
      TensorTrain::DenseCore{2,1,{Number(1),Number(0),Number(0),Number(1)}},
      TensorTrain::DenseCore{1,1,{Number(1),Number(0)}}});
  auto source=QuantumCircuit(initial);
  PhasePolynomial phase;phase.angles[3]=Real(0.31);phase.angles[6]=Real(0.17);
  source=source.appended(Gate::h(2)).appended(phase).appended(Gate::h(0)).appended(Gate::cx(1,2)).appended(phase).appended(Gate::h(1));
  check(TemporalSeparatorPlan::eligible(source,{}));
  check(!TemporalSeparatorPlan::eligible(QuantumCircuit(4).appended_many(source.operations()).appended(Gate::h(3)),{}));
  const auto* previous=std::getenv("CARRIER_TEMPORAL_SEPARATOR");
  const std::optional<std::string> saved=previous?std::optional<std::string>(previous):std::nullopt;
  setenv("CARRIER_TEMPORAL_SEPARATOR","1",1);
  ProbabilityContraction contraction(source,{Predicate::subcube(1,1)});
  ProbabilityContraction concurrent(source,{Predicate::subcube(1,1)});
  std::vector<Real> results(8);
  Parallel::for_each(results.size(),1,[&](std::size_t i){results[i]=concurrent.mass(Predicate::subcube(4,4));});
  const auto expected_mass=FactorContraction::mass(source,{Predicate::subcube(1,1),Predicate::subcube(4,4)});
  check(abs(contraction.mass(Predicate::subcube(4,4))-expected_mass)<Real(0.00005));
  for(const auto& result:results)check(abs(result-expected_mass)<Real(0.00005));
  const auto split=contraction.split(Predicate::every(),2);
  check(abs(split[1]-expected_mass)<Real(0.00005));
  check(contraction.mass(Predicate::subcube(1,0))==0);
  if(saved)setenv("CARRIER_TEMPORAL_SEPARATOR",saved->c_str(),1);else unsetenv("CARRIER_TEMPORAL_SEPARATOR");
  auto tiny_cores=initial.cores();
  for(auto& value:std::get<TensorTrain::DenseCore>(tiny_cores.front()).values)value=value*Number::decimal("1e-30");
  const auto tiny=QuantumCircuit(TensorTrain(std::move(tiny_cores))).appended_many(source.operations());
  TemporalSeparatorPlan scaled(tiny);const auto scaled_view=scaled.view(4,false);check(bool(scaled_view));
  check(!scaled_view->absolute);
  const auto ratio=scaled_view->projective.conditional_split(0,0,2);
  const auto ratio_total=ratio[0].complex().real+ratio[1].complex().real;
  check(ratio_total>0);
  const auto ordinary=FactorContraction::mass(source,{Predicate::subcube(4,0)});
  const auto mass=FactorContraction::mass(source);
  check(abs(ratio[0].complex().real/ratio_total-ordinary/mass)<Real(0.00005));
  TemporalSeparatorPlan temporal(source);
  for(unsigned mask:{0u,1u,3u,7u}) {
   auto ratios=temporal.view(mask|4,false);check(bool(ratios) && !ratios->absolute);
   auto view=temporal.view(mask|4);check(bool(view) && bool(view->absolute));check(temporal.view(mask|4)==view);
   for(unsigned pattern=0;pattern<8;++pattern)if((pattern&~mask)==0) {
    const auto values=view->absolute->split(mask,pattern,2);
    const auto weights=view->projective.conditional_split(mask,pattern,2);
    Real expected[2];
    for(unsigned branch=0;branch<2;++branch) {
     expected[branch]=FactorContraction::mass(source,{Predicate::subcube(mask,pattern),Predicate::subcube(4,branch?4:0)});
     check(abs(values[branch].complex().real-expected[branch])<Real(0.00005));
    }
    const auto total=weights[0].complex().real+weights[1].complex().real;
    if(expected[0]+expected[1]>0)check(abs(weights[0].complex().real/total-expected[0]/(expected[0]+expected[1]))<Real(0.00005));
   }
  }
 }
 coalescer_regression();
 detail::ExecutionCostProfile cost;cost.valid=true;cost.arithmetic=7;cost.memory=2;cost.compile=3;cost.launch=11;cost.transfer=5;cost.reuse=4;
 check(cost.score(10,20)==500 && cost.score(10,20,true)==611);
 check(!detail::ExecutionCostProfile::read("/nonexistent/carrier-cost","cpp",24).valid);
 const char* old_workspace=std::getenv("CARRIER_WORKSPACE_MIB");
 const std::optional<std::string> saved_workspace=old_workspace?std::optional<std::string>(old_workspace):std::nullopt;
 setenv("CARRIER_WORKSPACE_MIB","1",1);
 {
  auto first=WorkspaceBudget::try_reserve(768*1024,768*1024);check(bool(first));
  auto second=WorkspaceBudget::try_reserve(768*1024,128*1024);check(second.bytes()==256*1024);
  check(WorkspaceBudget::reserved_bytes()==1024*1024);
  check(!WorkspaceBudget::try_reserve(1,1));
  second={};check(WorkspaceBudget::reserved_bytes()==768*1024);
  auto moved=std::move(first);check(!first && bool(moved));
 }
 check(WorkspaceBudget::reserved_bytes()==0);
 {
  std::barrier held(8);
  std::vector<std::future<void>> workers;
  for(unsigned i=0;i<8;++i)workers.push_back(std::async(std::launch::async,[&]{
   auto lease=WorkspaceBudget::try_reserve(128*1024,128*1024);
   const bool granted=bool(lease);held.arrive_and_wait();
   const auto bytes=WorkspaceBudget::reserved_bytes();held.arrive_and_wait();
   check(granted && bytes==1024*1024);
  }));
  for(auto& worker:workers)worker.get();check(WorkspaceBudget::reserved_bytes()==0);
 }
 if(saved_workspace)setenv("CARRIER_WORKSPACE_MIB",saved_workspace->c_str(),1);else unsetenv("CARRIER_WORKSPACE_MIB");
 ContractionPlan::Scopes shapes{{Integer(1)<<140,7},{7,9}};
 const ContractionPlan::Topology frozen(shapes);shapes[0][0]=999;
 const auto first=ContractionPlan::compile(frozen);
 const auto second=ContractionPlan::compile(frozen);
 check(frozen.scopes()[0][0]==(Integer(1)<<140));
 check(first.work()==ContractionPlan::compile(frozen.scopes()).work());
 check(first.output_scopes().data()==second.output_scopes().data());
 for(std::size_t limit:{1,2,3})check(ContractionPlan::preview(frozen,{},limit).work()==ContractionPlan::preview(frozen.scopes(),{},limit).work());
 check(detail::integer_heap_bytes(Integer(1))==0);
 check(detail::integer_heap_bytes(Integer(1)<<4096)>=512);
 Factor small_values{{0,1},{{0,1},{1,2},{2,3},{3,4}}};
 auto wide_values=small_values;wide_values.entries[0]=Number(Integer(1)<<4096);
 check(AdaptiveFactor(wide_values).storage_bytes()>AdaptiveFactor(small_values).storage_bytes());
 for(auto next:{RepresentationPolicy::NextOperation::general,RepresentationPolicy::NextOperation::point,RepresentationPolicy::NextOperation::sum}) {
  RepresentationPolicy selection;selection.next_operation=next;
  auto optimized=AdaptiveFactor(small_values).optimized(selection);
  for(unsigned key=0;key<4;++key)check(optimized.at(key)==Number(key+1));
  auto again=optimized.optimized(selection);check(again.backend()==optimized.backend() && again.units()==optimized.units());
 }
 optimization::Policy unrecognized;
 for(unsigned id=0;id<192;++id){char name[5];std::snprintf(name,sizeof(name),"%04u",id);if(optimization::Policy::integrated(name))unrecognized=unrecognized.with(name,false);}
 auto independent=QuantumCircuit(2).appended(Gate::h(0)).appended(Gate::h(1));
 auto independent_graph=CircuitSliceFront::prepare(independent,unrecognized).graph;
 check(independent_graph.nodes().size()==2);
 check(independent_graph.nodes()[0].after.empty() && independent_graph.nodes()[1].after.empty());
 auto dependent_graph=CircuitSliceFront::prepare(independent.appended(Gate::cx(0,1)),unrecognized).graph;
 check(dependent_graph.nodes().back().after==std::vector<Integer>({0,1}));
 auto barrier=QuantumCircuit(2).appended(Gate::h(0)).end_layer().appended(Gate::h(1));
 auto barrier_graph=CircuitSliceFront::prepare(barrier,unrecognized).graph;
 check(barrier_graph.nodes()[1].after==std::vector<Integer>{0});
 auto filtered=independent.appended(QuantumFilter{Predicate::subcube(1,1)}).appended(Gate::x(1));
 auto filter_graph=CircuitSliceFront::prepare(filtered,unrecognized).graph;
 check(filter_graph.nodes()[2].after==std::vector<Integer>({0,1}));
 check(filter_graph.nodes()[3].after==std::vector<Integer>{2});
 auto wide=QuantumCircuit(20);for(unsigned q=0;q<20;++q)wide=wide.appended(Gate::h(q));
 PhasePolynomial interactions;
 for(unsigned a=0;a<8;++a)for(unsigned b=8;b<20;++b)interactions.angles[(Integer(1)<<a)|(Integer(1)<<b)]=Real(a+b+1)/100;
 wide=wide.appended(interactions);
 for(unsigned q=0;q<20;++q)wide=wide.appended(GateLibrary::make("rx",{Integer(q)},{Real(0.37)}));
 auto frontier=ChainPhasePlan::compile(wide);check(bool(frontier));check(frontier->uses_vertex_frontier());
 auto prefixes=frontier->prefix_cache(1);check(bool(prefixes));
 for(unsigned shot=0;shot<6;++shot){
  std::vector<std::pair<std::size_t,Real>> expected;std::size_t next=0;
  auto choose=[&](std::size_t q,const Real& p){return p!=1 && (p==0 || Real((q*17+shot*3)%97)/97>=p);};
  auto key=frontier->sample([&](std::size_t q,const Real& p){expected.emplace_back(q,p);return choose(q,p);});
  auto keys=frontier->sample_batch(1,[&](std::size_t,std::size_t q,const Real& p){check(expected.at(next++)==std::pair<std::size_t,Real>(q,p));return choose(q,p);},prefixes.get());
  check(keys.front()==key && next==20);
 }

 for(auto id:{"", "177", "0192", "9999", "000x", "0149"}) {
  check(!optimization::Policy::integrated(id));bool rejected=false;
  try{(void)optimization::Policy{}.enabled(id);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
 }
 auto gate=Gate::h(100);auto mapped=gate.remapped({7});check(mapped.targets()==std::vector<Integer>{7});check(mapped.matrix()==gate.matrix());check(mapped.symbolic_matrix()==gate.symbolic_matrix());
 bool rejected=false;try{(void)gate.remapped({7,8});}catch(const std::invalid_argument&){rejected=true;}check(rejected);
 const unsigned size=192;std::vector<SliceNode> nodes;
 for(unsigned i=0;i<size;++i) {
  SliceBoundary b;b.inputs.push_back({Integer(i),0});b.outputs.push_back({Integer(i+1),0});
  nodes.push_back({Integer(i),CarrierSlice::operations(b,{Gate::x(0)}),i?std::vector<Integer>{Integer(i-1)}:std::vector<Integer>{}});
 }
 SliceBoundary outer;outer.inputs.push_back({0,0});outer.outputs.push_back({Integer(size),0});
 SliceGraph original(outer,std::move(nodes)),graph=original;
 for(unsigned turn=0;turn<500;++turn) {
  auto index=std::size_t(turn%size);auto old=graph;
  graph=graph.replaced(index,1,graph.nodes()[index].slice);
  check(old.nodes()[index].id!=graph.nodes()[index].id);
  for(std::size_t i=1;i<size;++i)check(graph.nodes()[i].after==std::vector<Integer>{graph.nodes()[i-1].id});
 }
 check(original.nodes()[0].id==0 && original.nodes()[1].after==std::vector<Integer>{0});
 auto region=graph.region(63,2);graph=graph.replaced(63,2,CarrierSlice::composite(region));
 graph=graph.replaced(64,1,graph.nodes()[64].slice);check(graph.nodes().size()==size-1);
 // Repeated multi-node and single-node edits cross index compaction boundaries.
 // Compare each edit against a newly validated graph with a rebuilt index.
 {
  std::vector<SliceNode> dense_nodes;
  for(unsigned i=0;i<size;++i) {
   SliceBoundary b;b.inputs.push_back({Integer(i),0});b.outputs.push_back({Integer(i+1),0});
   std::set<Integer> after;if(i){after.insert(i-1);after.insert(0);after.insert(i/2);}
   dense_nodes.push_back({Integer(i),CarrierSlice::operations(b,{Gate::x(0)}),{after.begin(),after.end()}});
  }
  SliceGraph evolving(outer,std::move(dense_nodes));
  for(unsigned turn=0;turn<80;++turn) {
   const std::size_t count=1+turn%3,begin=(turn*37)%(evolving.nodes().size()-count+1);
   auto old=evolving;auto cut=evolving.region(begin,count);auto replacement=CarrierSlice::composite(cut);
   std::vector<SliceNode> flat;for(const auto& node:evolving.nodes())flat.push_back(node);
   const auto reference=SliceGraph(evolving.boundary(),std::move(flat),evolving.context()).replaced(begin,count,replacement);
   evolving=evolving.replaced(begin,count,std::move(replacement));
   check(evolving.nodes().size()==old.nodes().size()-count+1);
   for(std::size_t i=0;i<evolving.nodes().size();++i) {
    check(evolving.nodes()[i].id==reference.nodes()[i].id && evolving.nodes()[i].after==reference.nodes()[i].after);
    check(evolving.nodes()[i].slice.boundary()==reference.nodes()[i].slice.boundary());
   }
  }
 }
 // Conditioning uses logical output order, not sorted variable IDs; hidden
 // variables must still be summed. Exercise shared scopes for multiple splits.
 {
  const Integer a=(Integer(1)<<100)+3,b=a+8,h=a+4;
  std::vector<AdaptiveFactor> factors;
  factors.emplace_back(Factor{{a,h},{{0,1},{1,2},{2,3},{3,4}}});
  factors.emplace_back(Factor{{h,b},{{0,5},{1,6},{2,7},{3,8}}});
  ConditionalPlanCache cache(factors,{b,a});
  for(unsigned mask=0;mask<4;++mask)for(unsigned pattern=0;pattern<4;++pattern)if((pattern&~mask)==0) {
   Number expected=0;Number branches[2][2]{};
   for(unsigned av=0;av<2;++av)for(unsigned bv=0;bv<2;++bv)for(unsigned hv=0;hv<2;++hv) {
    const auto assignment=bv+2*av;if((assignment&mask)!=pattern)continue;
    const Number value=Number(1+av+2*hv)*Number(5+hv+2*bv);expected=expected+value;
    branches[0][bv]=branches[0][bv]+value;branches[1][av]=branches[1][av]+value;
   }
   for(unsigned bit=0;bit<2;++bit){const auto split=cache.split(mask,pattern,bit);check(split[0]==branches[bit][0] && split[1]==branches[bit][1]);}
   check(cache.mass(mask,pattern)==expected);
  }
 }
 std::vector<optimization::ShotSeed> seeds;for(unsigned i=0;i<37;++i)seeds.push_back({i+1,2,3,4});
 ShotRandomBatch batch;
 for(bool mode:{false,true,false}){
  batch.reset(seeds,mode);
  for(std::size_t i=0;i<seeds.size();++i){ShotRandom reference(seeds[i],mode);for(unsigned draw=0;draw<70;++draw)check(batch.uniform(i)==uniform_reference(reference));}
 }
 auto session=Carrier::quantum(3).session();session.gate("h",{0}).gate("cx",{0,1}).gate("h",{2});auto state=session.compile();
 auto distribution=state.distribution();
 auto large=state.sampling().sampler(distribution,Integer(37),4096);
 auto small=state.sampling().sampler(distribution,Integer(37),1);
 check(large.sample(513).counts==small.sample(513).counts);
 std::cout<<"scan follow-ups: policy, remap, persistent graph, RNG batch and cache eviction passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
