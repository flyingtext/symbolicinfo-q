#include "../../src/contraction/deferred/back/exact-slicing-workspace/float_strategy.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
#include "../../src/contraction/deferred/back/boundary-pattern/proxy.hpp"
#include "carrier/contraction/deferred/back/float_conditioning_memo.hpp"
#include "../../src/contraction/deferred/back/cut-exchange/strategy.hpp"
#include <iostream>
#include "carrier/common/execution/parallel.hpp"
#include "../../src/sampling/individual/back/gpu-histogram/strategy.hpp"
#include "../../src/contraction/deferred/back/device-buffer-budget/strategy.hpp"
#include "../../src/contraction/deferred/back/gpu-demand/strategy.hpp"
#include "../../src/contraction/deferred/back/gpu-inflight-windows/strategy.hpp"
#include <thread>
#include "../../src/contraction/deferred/back/gpu-metadata-scratch/proxy.hpp"
#include "../../src/contraction/deferred/back/gpu-topology-preparation/command.hpp"
#include "../../src/contraction/deferred/back/gpu-prepare/proxy.hpp"
#include "carrier/contraction/deferred/back/webgpu_graph_program.hpp"
#include "../../src/contraction/deferred/back/gpu-uniform/strategy.hpp"
#include "../../src/contraction/deferred/back/gpu-constants/proxy.hpp"
#include "../../src/contraction/deferred/back/gpu-outer/strategy.hpp"
#include "../../src/contraction/deferred/back/webgpu/hybrid_conditioning.hpp"
#include "carrier/common/execution/compute_backend.hpp"
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("cut exchange check failed");}
void near(Number a,Number b){auto x=a.complex(),y=b.complex();check(std::abs(x.real-y.real)+std::abs(x.imag-y.imag)<0.0001f);}
int main(){try{
 for(bool adaptive:{true,false,true}) {
  ContractionPlan::FloatSession session(optimization::Policy{}.with("0008",adaptive).with("0072",false).with("0167",false));
  const std::vector<AdaptiveFactor> input{
   AdaptiveFactor(Factor{{0},{{0,Real(0.5)},{1,Real(1.5)}}}),
   AdaptiveFactor(Factor{{10,11},{{0,Real(0.25)},{1,Real(0.5)},{2,Real(0.75)},{3,Real(1)}}})};
  for(unsigned repeat=0;repeat<2;++repeat) {
   ContractionPlan::FloatStats stats;auto value=ContractionPlan::floating_sum(input,1,1<<20,&stats,&session,nullptr,false);
   check(bool(value));near(*value,Number(5));check(stats.cuts==(adaptive?1u:2u));
   if(repeat)check(stats.reused_plan);
  }
 }

 {
  const ContractionPlan::Scopes original{{0,1,2},{1,2,3}};
  for(bool capacity:{true,false}) {
   auto scopes=original;auto plan=ContractionPlan::compile(scopes);
   Integer arena=0;std::vector<Integer> cuts;unsigned builds=0,layouts=0;
   const bool accepted=optimization::SequentialFloatWorkspace::prepare(scopes,plan,arena,cuts,1,
    [&](const auto&,const auto& candidate){check(candidate.width()<=1);++layouts;return candidate.workspace_bytes();},
    [&](const Integer&){return capacity;},
    [&](const auto& input){++builds;return ContractionPlan::compile(input);});
   check(accepted==capacity && layouts>0 && builds==cuts.size());
   check(std::is_sorted(cuts.begin(),cuts.end()));
   if(capacity)check(plan.width()<=1 && cuts.size()<4);
   else check(cuts.size()==4);
  }
 }

 for(int magnitude:{-100,100}) for(bool separated:{true,false,true}) {
  ContractionPlan::FloatSession session(optimization::Policy{}.with("0080",separated));
  const Number large=Real(std::ldexp(Real(1),magnitude));
  std::vector<AdaptiveFactor> input{AdaptiveFactor(Factor{{0},{{0,large},{1,large}}}),AdaptiveFactor(Factor{{1},{{0,large},{1,large}}})};
  std::int64_t exponent=0;bool rejected=false;std::optional<Number> value;
  try {value=ContractionPlan::floating_sum(input,2,1<<20,nullptr,&session,nullptr,false,&exponent);}
  catch(const std::domain_error& error) {rejected=std::string(error.what())=="non-finite numbers are not supported";}
  if(separated) {check(!rejected && value);check(exponent==2*magnitude+2);near(*value,Number(1));}
  else if(magnitude>0) check(rejected);
  else {check(!rejected && value);check(value->is_zero() && exponent==0);}
 }

 for(bool separated:{true,false,true}) {
  auto policy=optimization::Policy{}.with("0080",separated);
  std::vector<AdaptiveFactor> input{AdaptiveFactor(Factor{{0},{{0,Real(0.25)},{1,Real(0.5)}}})};
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  for(unsigned repeat=0;repeat<2;++repeat) {
   std::int64_t exponent=0;
   auto result=ContractionPlan::floating_sum(input,2,1<<20,&stats,&session,nullptr,false,&exponent);
   check(bool(result));near(BinaryScale::apply(*result,-int(exponent)),Number(Real(0.75)));
   check(separated?exponent!=0:exponent==0);
  }
 }

 {
  std::vector<AdaptiveFactor> input{AdaptiveFactor(Factor{{0},{{0,Real(0.125)},{1,Real(0.25)}}})};
  ConditionedComputeGraph graph;ContractionPlan::FloatSession session;
  check(bool(ContractionPlan::floating_sum(input,2,1<<20,nullptr,&session,&graph,false)));
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  for(bool separated:{true,false,true}) {
   graph.optimizations=graph.optimizations.with("0080",separated);
   for(unsigned repeat=0;repeat<2;++repeat) {
    std::int64_t exponent=0;auto value=ComputeExecutor::sliced(graph,&exponent);check(bool(value));
    near(BinaryScale::apply(Number(*value),-int(exponent)),Number(Real(0.375)));
    check(separated?exponent==-1:exponent==0);
   }
  }
  ComputeExecutor::select(saved);
 }
 for(bool adaptive:{true,false,true}) for(bool separated:{true,false,true}) for(bool identities:{true,false,true}) {
  auto policy=optimization::Policy{}.with("0008",adaptive).with("0028",identities).with("0080",separated);
  Factor wide;for(unsigned q=0;q<17;++q)wide.variables.emplace_back(q);
  for(unsigned key=0;key<64;++key)wide.entries.emplace(key,Number(Real(0.5)));
  std::vector<AdaptiveFactor> input{AdaptiveFactor(wide),AdaptiveFactor(Factor{{0},{{0,1}}})};
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  for(bool scaled:{false,true}) {
   std::int64_t exponent=0;
   auto value=ContractionPlan::floating_sum(input,2,16*1024*1024,&stats,&session,nullptr,true,scaled?&exponent:nullptr);
   check(bool(value) && stats.granular_carriers>0);
   check(exponent>=-1024 && exponent<=1024);
   near(BinaryScale::apply(*value,-int(exponent)),Number(16));
  }
 }

 for(bool separated:{true,false,true}) for(bool parallel:{true,false,true}) {
  ConditionedComputeGraph graph;graph.optimizations=optimization::Policy{}.with("0023",parallel).with("0080",separated);
  graph.cells=196608;graph.constants.assign(131072,Complex{Real(0.75),Real(0.25)});
  ConditionedProjection projection;projection.low.resize(2048);projection.high.resize(64);
  for(unsigned i=0;i<2048;++i)projection.low[i]=i;
  for(unsigned i=0;i<64;++i)projection.high[i]=i<<11;
  ConditionedInput input;input.size=131072;input.constant_size=131072;input.projection=projection;
  graph.inputs={input};ConditionedStep step;step.output=1;step.size=65536;step.axis=0;step.inputs={{0,projection}};
  graph.steps={step};graph.roots={1};
  webgpu_detail::ConditioningWorkQueue queue(1,graph.optimizations);
  const auto result=webgpu_detail::HybridConditioning::run(graph,{0,0},{},[](std::size_t){return webgpu_detail::ConditioningLane{0,0,0};},queue,1);
  check(result.lanes==1 && result.sums.size()==1);
  if(Parallel::concurrency()>=3)check(result.tensor_tasks>=2);
  const auto value=result.sums[0];
  check(separated?value.exponent==1:value.exponent==0);
  near(Number(Complex{std::ldexp(value.value.real,int(value.exponent)),std::ldexp(value.value.imag,int(value.exponent))}),Number(Complex{Real(1.5),Real(0.5)}));
 }

 for(bool share:{true,false,true})for(bool uniform:{false,true}){
  ConditionedComputeGraph graph;graph.key_count=3;graph.inputs.resize(1);
  graph.optimizations=optimization::Policy{}.with("0147",share).with("0098",uniform);
  optimization::GpuUniformLanes strategy(graph.optimizations);
  optimization::GpuKeyPatterns plan(graph,{0,1,0},{0,0,0},{1},{0},strategy);
  check(plan.patterns[0]==(share?std::vector<std::uint32_t>{0,1,0}:std::vector<std::uint32_t>{0,1,2}));
  check(plan.representatives[0].size()==(share?2u:3u));check(plan.slots[0]==(share?2u:3u));
  check(plan.changed[0]==std::vector<unsigned char>({0,1,0}));check(plan.varying[0] && !plan.uniform[0]);
  optimization::GpuKeyPatterns same(graph,{0,0,0},{0,0,0},{1},{0},strategy);
  check(!same.varying[0] && same.uniform[0]==uniform);check(same.slots[0]==(share?1u:3u));
 }

 const ContractionPlan::Scopes original{{2,3,7},{1,2,6},{0,2,5},{1,2,5},{0,1,6},{3,4,5},{0,1,2},{1,2,5},{1,4,6},{0,4,7},{1,2,7},{1,3,7}};
 std::vector<AdaptiveFactor> factors;for(const auto& shape:original){Factor f{shape,{}};for(unsigned k=0;k<8;++k)f.entries.emplace(k,Number(Real(0.5f)+Real(k%3)/16));factors.emplace_back(f);}
 Number expected;for(unsigned key=0;key<256;++key){Number product=1;for(const auto& f:factors){Integer local=0;for(unsigned j=0;j<f.variables().size();++j)if((key>>f.variables()[j].convert_to<unsigned>())&1)local|=Integer(1)<<j;product=product*f.at(local);}expected=expected+product;}
 for(bool adaptive:{true,false,true})for(bool exchange:{false,true}) {
  ContractionPlan::FloatSession session(optimization::Policy{}.with("0008",adaptive).with("0167",exchange));
  for(unsigned repeat=0;repeat<2;++repeat) {
   ContractionPlan::FloatStats stats;auto value=ContractionPlan::floating_sum(factors,2,1<<20,&stats,&session,nullptr,false);
   check(bool(value));near(*value,expected);check(stats.cuts>0 && stats.width<=2);
   if(repeat)check(stats.reused_plan);
  }
 }
 for(bool owner:{false,true})for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0167",enabled).with("0168",owner);ContractionPlan::FloatSession session(policy);
  ContractionPlan::FloatStats stats;auto result=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,nullptr,false);check(bool(result));near(*result,expected);
  check(enabled?stats.exchanged_cuts>0:stats.exchanged_cuts==0);if(!enabled)check(stats.recovered_cuts==0);check(stats.width<=3);check(stats.workspace_bytes<=(1u<<20));
  auto again=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,nullptr,false);check(again && stats.reused_plan);near(*again,expected);
  // Exercise the same recovery kernel with exact work and a controllable arena bound.
  for(bool fits_budget:{false,true}){
   ContractionPlan::Scopes full{{0},{1}},scopes{{},{}};auto plan=ContractionPlan::compile(scopes);std::vector<Integer> cuts{0,1};std::size_t arena=0,recovered=0,exchanged=0;
   auto make_plan=[](const auto& input,const std::set<Integer>& retained,unsigned){return ContractionPlan::compile(input,retained);};
   auto layout=[](const auto&,const auto& p){return p.width();};auto work=[](const auto&,const auto&,const auto& selected)->Integer{return Integer(1)<<selected.size();};auto fits=[&](std::size_t){return fits_budget;};
   optimization::cut_exchange(policy).execute([&]{optimization::improve_cuts(full,scopes,plan,cuts,arena,recovered,exchanged,2,make_plan,layout,work,fits);});
   check(cuts.size()==(enabled&&fits_budget?0u:2u));check(recovered==(enabled&&fits_budget?2u:0u));check(exchanged==0);
  }
 }
 for(bool gray_order:{false,true})for(bool direct:{true,false,true})for(bool keep:{false,true}) for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0031",gray_order).with("0024",direct).with("0082",keep).with("0083",enabled);
  auto layout=FloatConditioningMemo::compile({{5,110,1},{10,100,1}},4,1,4096,policy);bool complete=false;for(const auto& table:layout.tables())complete|=table.complete;check(complete==enabled);check(layout.bytes()<=4096);
  for(const auto& table:layout.tables()) {
   check(table.direct_bits==direct);
   for(unsigned assignment=0;assignment<16;++assignment){std::size_t expected=0;for(std::size_t i=0;i<table.bits.size();++i)expected|=((assignment>>table.bits[i])&1u)<<i;check(table.index(Integer(assignment))==(table.complete?expected:0));}
  }
  for(unsigned ordinal=0;ordinal<16;++ordinal){unsigned gray=gray_order?(ordinal^(ordinal>>1)):ordinal,expected=0;for(std::size_t i=0;i<layout.gray_order().size();++i)expected|=((gray>>i)&1u)<<layout.gray_order()[i];check(layout.assignment(Integer(ordinal))==Integer(expected));}
  auto empty=FloatConditioningMemo::compile({{5,110,1}},4,1,0,policy);check(empty.bytes()==0);
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  auto result=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,nullptr,false);check(bool(result));near(*result,expected);if(!enabled)check(stats.memo_tables==0);
  auto repeated=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,nullptr,false);check(bool(repeated));near(*repeated,expected);check(stats.reused_plan==keep);
  auto changed=factors;Factor first;first.variables=changed[0].variables();for(unsigned k=0;k<8;++k)first.entries.emplace(k,changed[0].at(k)*Number(2));changed[0]=AdaptiveFactor(first);
  auto modified=ContractionPlan::floating_sum(changed,3,1<<20,&stats,&session,nullptr,false);check(bool(modified));near(*modified,expected*Number(2));check(stats.reused_plan==keep);

 }
 for(bool separated:{true,false,true})for(bool device_limit:{false,true}) for(bool gray:{false,true}) for(bool enabled:{false,true}) for(bool memo:{false,true}) {
  auto policy=optimization::Policy{}.with("0080",separated).with("0066",device_limit).with("0072",enabled).with("0083",memo).with("0031",gray);
  std::vector<AdaptiveFactor> inputs;
  for(const auto& shape:ContractionPlan::Scopes{{0,1,2,3},{4,5,6,7}}){Factor f{shape,{}};for(unsigned k=0;k<16;++k)f.entries.emplace(k,Number(Complex{Real(0.5f)+Real(k%3)/32,Real(int(k%3)-1)/64}));inputs.emplace_back(f);}
  Number oracle;for(unsigned key=0;key<256;++key)oracle=oracle+inputs[0].at(key&15)*inputs[1].at(key>>4);
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  auto actual=ContractionPlan::floating_sum(inputs,1,1<<20,&stats,&session,nullptr,false);check(bool(actual));near(*actual,oracle);
  check(stats.outer_contraction==enabled);check(enabled?stats.evaluated_assignments<stats.assignments:stats.evaluated_assignments==stats.assignments);
  auto repeated=ContractionPlan::floating_sum(inputs,1,1<<20,&stats,&session,nullptr,false);check(repeated && stats.reused_plan);near(*repeated,oracle);
  ConditionedComputeGraph graph;
  check(bool(ContractionPlan::floating_sum(inputs,1,1<<20,nullptr,&session,&graph,false)));
  check(bool(graph.outer)==enabled);
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  for(bool device_memo:{false,true}) for(bool uniform_reuse:{true,false}) for(bool reuse_constants:{true,false,true}) for(bool device_outer:{true,false,true}) {
   graph.optimizations=policy.with("0095",device_memo).with("0096",device_outer).with("0093",reuse_constants).with("0098",uniform_reuse);
   const auto before=ComputeExecutor::statistics();
   auto device=ComputeExecutor::sliced(graph);check(bool(device));near(Number(*device),oracle);
   const auto after=ComputeExecutor::statistics();
   check(after.sliced_outer_queries-before.sliced_outer_queries==(enabled&&device_outer?1u:0u));
   auto warm=ComputeExecutor::sliced(graph);check(bool(warm));near(Number(*warm),oracle);
   auto warm_stats=ComputeExecutor::statistics();
   check(reuse_constants?warm_stats.sliced_constant_upload_bytes==after.sliced_constant_upload_bytes:warm_stats.sliced_constant_upload_bytes>after.sliced_constant_upload_bytes);

   auto scaled=graph;for(auto& z:scaled.constants){z.real=std::ldexp(z.real,100);z.imag=std::ldexp(z.imag,100);}
   if(separated) {
    std::int64_t exponent=0;auto large=ComputeExecutor::sliced(scaled,&exponent);check(bool(large));check(exponent>128 && exponent<512);
    near(Number(Complex{Real(std::ldexp(double(large->real),int(exponent-200))),Real(std::ldexp(double(large->imag),int(exponent-200)))}),oracle);
   } else {
    bool rejected=false;
    try {std::int64_t exponent=0;(void)ComputeExecutor::sliced(scaled,&exponent);}
    catch(const std::runtime_error& error) {rejected=std::string(error.what())=="GPU sliced contraction produced a non-finite value";}
    check(rejected);
   }

  }
  auto keys=graph;keys.key_count=2;
  keys.constants.insert(keys.constants.end(),graph.constants.begin(),graph.constants.end());
  for(bool joint:{false,true}){
   keys.optimizations=policy.with("0097",joint);
   auto values=ComputeExecutor::sliced_many(keys);check(values && values->size()==2);
   for(auto value:*values)near(Number(value),oracle);
  }
  ComputeExecutor::select(saved);

 }
 for(bool gray:{false,true}) {
  auto layout=FloatConditioningMemo::compile({{1,8,1},{2,1,1},{4,4,1},{8,2,1}},4,1,1024,optimization::Policy{}.with("0031",gray));
  check(layout.gray_order()==(gray?std::vector<std::size_t>{1,3,2,0}:std::vector<std::size_t>{0,1,2,3}));
  std::set<Integer> seen;Integer previous=0;
  for(Integer i=0;i<16;++i){Integer value=layout.assignment(i);check(seen.insert(value).second);if(!gray)check(value==i);
   if(gray && i!=0){Integer changed=value^previous;check(changed!=0 && (changed&(changed-1))==0);}previous=value;}
  check(seen.size()==16);
 }
 {
  ConditionedComputeGraph graph;graph.inputs.resize(2);graph.roots={0,1};graph.key_count=1;graph.outer=ConditionedOuterPlan{};graph.outer->cells=8;
  const std::vector<std::uint32_t> dependencies{3,12};const std::vector<std::uint64_t> slots{4,4},bytes{64,64};
  for(bool enabled:{false,true}){
   graph.optimizations=optimization::Policy{}.with("0096",enabled);
   optimization::GpuOuterContraction plan(graph,dependencies,slots,bytes,16,16,128);
   check(plan.use_outer==enabled);check(plan.outer_bytes==(enabled?128u:16u));check(plan.mandatory==(enabled?128u:0u));
   optimization::GpuOuterContraction limited(graph,dependencies,slots,bytes,16,16,127);check(!limited.use_outer);
   optimization::GpuOuterContraction incomplete(graph,std::vector<std::uint32_t>{3,4},slots,bytes,16,16,128);check(!incomplete.use_outer);
   optimization::GpuOuterContraction no_saving(graph,dependencies,std::vector<std::uint64_t>{8,8},bytes,16,16,128);check(!no_saving.use_outer);
   unsigned commands=0;plan.dispatch(graph,[&](unsigned pipeline,std::uint32_t,std::uint32_t,std::uint32_t,std::array<std::uint32_t,8>){check(pipeline==4);++commands;});check(commands==(enabled?1u:0u));
   if(enabled){
    webgpu_detail::CpuConditioningResult cpu;
    for(std::size_t ordinal:{3u,0u,1u,6u})cpu.rows.push_back({ordinal,{{Real(ordinal+1),Real(-1)},std::int64_t(10+ordinal)}});
    std::vector<std::vector<std::uint32_t>> patterns{{0},{0}},representatives{{0},{0}};
    std::vector<std::vector<unsigned char>> filled(2,std::vector<unsigned char>(4));const std::vector<std::uint32_t> offsets{0,4};
    std::array<std::array<Real,4>,8> memory{};unsigned writes=0;
    auto lane=[&](std::size_t ordinal){return plan.lane<webgpu_detail::ConditioningLane>(ordinal,graph,dependencies,representatives,optimization::ConditioningSchedule(optimization::Policy{}.with("0031",false)));};
    auto uploaded=optimization::GpuOuterContraction::upload(cpu,graph,dependencies,patterns,filled,offsets,lane,[&](std::size_t offset,const auto& values){++writes;std::copy(values.begin(),values.end(),memory.begin()+offset/16);});
    check(uploaded==64 && writes==3);
    check(memory[0][0]==1 && memory[1][0]==2 && memory[3][0]==4 && memory[6][0]==7);
    check(memory[0][2]==10 && memory[6][2]==16 && memory[6][1]==-1);
    check(filled[0]==std::vector<unsigned char>({1,1,0,1}) && filled[1]==std::vector<unsigned char>({0,0,1,0}));
   }

  }
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  for(bool enabled:{true,false,true}){
   DenseComputeGraph graph;graph.optimizations=optimization::Policy{}.with("0093",enabled);graph.constants={{1,0},{2,0}};graph.cells=3;
   graph.steps.push_back({2,0,2,{0},{0,1}});graph.roots={{2,1}};
   auto first=ComputeExecutor::graph(graph);check(first && first->size()==1);near(Number((*first)[0][0]),Number(3));
   const auto before=ComputeExecutor::statistics();auto again=ComputeExecutor::graph(graph);check(bool(again));near(Number((*again)[0][0]),Number(3));
   const auto after=ComputeExecutor::statistics();check(after.upload_bytes-before.upload_bytes==(enabled?0u:16u));
   graph.constants[1]={4,0};auto changed=ComputeExecutor::graph(graph);check(bool(changed));near(Number((*changed)[0][0]),Number(5));
  }
  ComputeExecutor::select(saved);
 }
 for(bool enabled:{false,true}){
  optimization::GpuConstantPool pool;ConditionedComputeGraph graph;graph.optimizations=optimization::Policy{}.with("0093",enabled);
  graph.inputs.resize(2);for(auto& input:graph.inputs)input.constant_size=2;graph.constants={{1,0},{2,0},{1,0},{2,0}};
  const auto rows=pool.prepare(graph,{0,2},4);check(rows[0]==0 && rows[1]==(enabled?0u:2u));check(pool.constants.size()==(enabled?2u:4u));
  auto write=[](std::size_t,const Complex*,std::size_t){};check(pool.upload(write)==(enabled?16u:32u));
  pool.prepare(graph,{0,2},4);check(pool.upload(write)==(enabled?0u:32u));
  for(unsigned n=3;n<7;++n){graph.constants={{Real(n),0},{2,0},{Real(n),0},{2,0}};auto mapped=pool.prepare(graph,{0,2},4);check(pool.constants.size()<=4);check(pool.constants[mapped[0]].real==Real(n));pool.upload(write);}
  check(pool.epoch>0);
  std::vector<Complex> previous{{1,0},{2,0},{3,0}},current{{1,0},{4,0},{3,0}};std::size_t offset=99;
  auto uploaded=optimization::ChangedGraphConstants::upload(previous,current,graph.optimizations,[&](std::size_t begin,const Complex*,std::size_t){offset=begin;});
  check(uploaded==(enabled?8u:24u));check(offset==(enabled?8u:0u));check(previous==current);
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=1;graph.key_count=1;graph.cut_count=2;graph.constants={{Real(0.75),Real(0.25)}};
  ConditionedInput input;input.size=1;input.constant_size=1;input.projection={{0},{0}};graph.inputs={input};graph.roots={0};
  for(bool enabled:{true,false,true}){
   graph.optimizations=optimization::Policy{}.with("0098",enabled);
   auto first=ComputeExecutor::sliced(graph);check(bool(first));near(Number(*first),Number(Complex{3,1}));
   const auto before=ComputeExecutor::statistics();auto warm=ComputeExecutor::sliced(graph);check(bool(warm));near(Number(*warm),Number(Complex{3,1}));
   const auto after=ComputeExecutor::statistics();
   check(enabled?after.sliced_skipped_dispatches>before.sliced_skipped_dispatches:after.sliced_skipped_dispatches==before.sliced_skipped_dispatches);
   check(after.sliced_uniform_cells-before.sliced_uniform_cells==(enabled?1u:0u));
   graph.constants[0]={Real(0.5),Real(-0.25)};auto changed=ComputeExecutor::sliced(graph);check(bool(changed));near(Number(*changed),Number(Complex{2,-1}));
   graph.constants[0]={Real(0.75),Real(0.25)};
  }
  graph.key_count=3;
  for(bool share:{true,false,true})for(bool uniform:{false,true}){
   graph.optimizations=optimization::Policy{}.with("0147",share).with("0098",uniform);
   for(bool changed:{false,true,false}){
    graph.constants={{Real(0.75),Real(0.25)},{Real(0.5),Real(-0.25)},{changed?Real(0.25):Real(0.75),Real(0.25)}};
    auto values=ComputeExecutor::sliced_many(graph);check(values && values->size()==3);
    near(Number((*values)[0]),Number(Complex{3,1}));near(Number((*values)[1]),Number(Complex{2,-1}));
    near(Number((*values)[2]),Number(Complex{changed?Real(1):Real(3),1}));
   }
  }
  graph.key_count=2;graph.constants={{Real(0.75),Real(0.25)},{Real(0.5),Real(-0.25)}};
  for(bool enabled:{false,true}){
   graph.optimizations=optimization::Policy{}.with("0098",enabled);
   auto before=ComputeExecutor::statistics();auto values=ComputeExecutor::sliced_many(graph);check(values && values->size()==2);
   near(Number((*values)[0]),Number(Complex{3,1}));near(Number((*values)[1]),Number(Complex{2,-1}));
   check(ComputeExecutor::statistics().sliced_uniform_cells==before.sliced_uniform_cells);
  }
  ComputeExecutor::select(saved);
 }
 for(bool enabled:{false,true}){
  optimization::GpuUniformLanes strategy(optimization::Policy{}.with("0098",enabled));
  check(strategy.uniform(0,false)==enabled);check(!strategy.uniform(1,false) && !strategy.uniform(0,true));
  std::vector<unsigned> modes{2,2},meta{1,1,1,1};std::vector<bool> uniform{true,false};
  check(strategy.skip(0,2,modes,uniform,meta,0,2,2)==enabled);
  meta[3]=0;check(!strategy.skip(0,2,modes,uniform,meta,0,2,2));meta[3]=1;modes[1]=1;check(!strategy.skip(0,2,modes,uniform,meta,0,2,2));
 }
 for(bool enabled:{false,true}){
  ConditionedComputeGraph graph;graph.cells=1;graph.optimizations=optimization::Policy{}.with("0092",enabled);
  optimization::PreparedGpuTopology<int> cache;unsigned builds=0;auto build=[&]{return int(++builds);};
  cache.get(graph,build);graph.constants={{7,0}};cache.get(graph,build);check(builds==(enabled?1u:2u));
  graph.inputs.resize(1);graph.inputs[0].projection.low={0};auto old_builds=builds;cache.get(graph,build);check(builds==old_builds+1);
  graph.inputs[0].projection.low={1};old_builds=builds;cache.get(graph,build);check(builds==old_builds+1);

  for(unsigned cells=2;cells<7;++cells){graph.cells=cells;cache.get(graph,build);}graph.cells=1;auto before=builds;cache.get(graph,build);check(builds==before+1);
  unsigned generation=1,previous=1,calls=0;
  optimization::PreparedGpuBindings::refresh(graph.optimizations,generation,previous,[&]{++calls;});check(calls==(enabled?0u:1u));
  generation=2;optimization::PreparedGpuBindings::refresh(graph.optimizations,generation,previous,[&]{++calls;});check(previous==2 && calls==(enabled?1u:2u));
  optimization::PreparedGpuTopology<int> retry;bool failed=false;
  try{retry.get(graph,[]()->int{throw std::runtime_error("prepare failed");});}catch(const std::runtime_error&){failed=true;}check(failed);check(retry.get(graph,[]{return 42;})==42);
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=1;graph.cut_count=2;graph.constants={{Real(0.75),Real(0.25)}};
  ConditionedInput input;input.size=1;input.constant_size=1;input.projection={{0},{0}};graph.inputs={input};graph.roots={0};
  for(bool enabled:{true,false,true}){
   graph.optimizations=optimization::Policy{}.with("0092",enabled);
   auto first=ComputeExecutor::sliced(graph);check(bool(first));near(Number(*first),Number(Complex{3,1}));
   auto before=ComputeExecutor::statistics();auto warm=ComputeExecutor::sliced(graph);check(bool(warm));near(Number(*warm),Number(Complex{3,1}));auto after=ComputeExecutor::statistics();
   check(after.sliced_plan_builds-before.sliced_plan_builds==(enabled?0u:1u));check(after.sliced_plan_hits-before.sliced_plan_hits==(enabled?1u:0u));
   check(enabled?after.sliced_bind_group_builds==before.sliced_bind_group_builds:after.sliced_bind_group_builds>before.sliced_bind_group_builds);
  }
  const auto program=WebGpuGraphProgram::compile({{0,1}},{{0,{0},0},{1,{1},1}},{2});check(bool(program));
  Factor factor{{0,1},{}};for(unsigned k=0;k<4;++k)factor.entries.emplace(k,Number(Real(0.25)));std::vector<AdaptiveFactor> factors{AdaptiveFactor(factor)};
  for(bool enabled:{true,false,true}){
   RepresentationPolicy policy;policy.optimizations=optimization::Policy{}.with("0092",enabled);
   auto first=program->execute(factors,policy);check(first && first->size()==1);near(first->front().at(0),Number(1));
   auto before=ComputeExecutor::statistics();auto warm=program->execute(factors,policy);check(bool(warm));near(warm->front().at(0),Number(1));auto after=ComputeExecutor::statistics();
   check(after.jobs-before.jobs==(enabled?0u:2u));
  }
  ComputeExecutor::select(saved);
 }
 {
  struct Mutex {bool held=false;unsigned locks=0;void lock(){check(!held);held=true;++locks;}void unlock(){check(held);held=false;}} mutex;
  std::atomic<ComputeBackend> mode{ComputeBackend::webgpu};
  for(bool enabled:{false,true}){
   auto policy=optimization::Policy{}.with("0064",enabled);auto before=mutex.locks;
   check(optimization::GpuTopologyPreparation{}.selected(mode,mutex,policy)==ComputeBackend::webgpu);check(mutex.locks-before==(enabled?0u:1u));
   ConditionedComputeGraph graph;graph.optimizations=policy;unsigned prepared=0;
   auto result=optimization::GpuTopologyPreparation{}.execute(std::span(&graph,1),mutex,[&](const auto&){check(mutex.held!=enabled);++prepared;},[&]{check(mutex.held);return 42;});check(result==42 && prepared==1 && !mutex.held);
   bool failed=false;try{optimization::GpuTopologyPreparation{}.execute(std::span(&graph,1),mutex,[](const auto&){throw std::runtime_error("prepare failed");},[]{return 0;});}catch(const std::runtime_error&){failed=true;}check(failed && !mutex.held);
  }
  std::vector<ConditionedComputeGraph> graphs(2);graphs[0].cells=1;graphs[1].cells=2;graphs[0].optimizations=optimization::Policy{}.with("0064",false);graphs[1].optimizations=optimization::Policy{}.with("0064",true);
  std::vector<unsigned> order;optimization::GpuTopologyPreparation{}.execute(graphs,mutex,[&](const auto& graph){check(mutex.held==(graph.cells==1));order.push_back(graph.cells);},[&]{check(mutex.held);order.push_back(3);});check(order==std::vector<unsigned>({2,1,3}));
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=1;graph.cut_count=2;graph.constants={{Real(0.75),Real(0.25)}};
  ConditionedInput input;input.size=1;input.constant_size=1;input.projection={{0},{0}};graph.inputs={input};graph.roots={0};
  std::vector<ConditionedComputeGraph> mixed;
  for(bool enabled:{false,true}){
   graph.optimizations=optimization::Policy{}.with("0064",enabled).with("0092",false);
   auto scalar=ComputeExecutor::sliced(graph);check(bool(scalar));near(Number(*scalar),Number(Complex{3,1}));
   auto many=ComputeExecutor::sliced_many(graph);check(many && many->size()==1);near(Number(many->front()),Number(Complex{3,1}));mixed.push_back(graph);
   auto bad=graph;bad.inputs[0].projection.low={99};bool failed=false;try{ComputeExecutor::sliced(bad);}catch(const std::invalid_argument&){failed=true;}check(failed);
  }
  auto pipeline=ComputeExecutor::sliced_pipeline(mixed);check(pipeline && pipeline->size()==2);for(const auto& row:*pipeline){check(row.size()==1);near(Number(row.front()),Number(Complex{3,1}));}
  ComputeExecutor::select(saved);
 }
 for(bool enabled:{false,true}){
  optimization::GpuMetadataScratch pool;auto policy=optimization::Policy{}.with("0067",enabled);
  auto first=pool.acquire(policy);first->metadata.resize(2048,7);auto second=pool.acquire(policy);check((first==second)==enabled);
  if(enabled)check(second->metadata.capacity()>=2048);else check(second->metadata.empty());
  second->metadata.assign(3,2);check(second->metadata==std::vector<std::uint32_t>({2,2,2}));
  auto blocks=second->blocks(std::vector<std::uint32_t>{1},std::vector<unsigned>{1,2,256,1},std::vector<unsigned>{1,1,1,1},std::vector<bool>{false,false,false,false});
  check(blocks==std::vector<std::pair<std::uint32_t,std::uint32_t>>({{0,2},{2,3},{3,4}}));
  auto fresh=pool.acquire(policy.with("0067",false));fresh->blocks(std::vector<std::uint32_t>{2},std::vector<unsigned>{1},std::vector<unsigned>{1},std::vector<bool>{false});
  auto later=pool.acquire(policy);auto changed=later->blocks(std::vector<std::uint32_t>{2},std::vector<unsigned>{1},std::vector<unsigned>{1},std::vector<bool>{false});check(changed==std::vector<std::pair<std::uint32_t,std::uint32_t>>({{0,1}}));
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=1;graph.cut_count=2;graph.constants={{Real(0.75),Real(0.25)}};
  ConditionedInput input;input.size=1;input.constant_size=1;input.projection={{0},{0}};graph.inputs={input};graph.roots={0};
  std::vector<ConditionedComputeGraph> mixed;
  for(bool enabled:{true,false,true,false}){
   graph.optimizations=optimization::Policy{}.with("0067",enabled);
   for(unsigned repeat=0;repeat<2;++repeat){auto result=ComputeExecutor::sliced(graph);check(bool(result));near(Number(*result),Number(Complex{3,1}));}
   mixed.push_back(graph);
  }
  mixed[1].cells=2;mixed[1].key_count=2;mixed[1].constants={{Real(0.75),Real(0.25)},{1,0},{Real(0.5),Real(-0.25)},{1,0}};
  auto extra=input;extra.output=1;extra.constant=1;mixed[1].inputs.push_back(extra);mixed[1].roots.push_back(1);
  mixed[2]=mixed[1];mixed[2].optimizations=optimization::Policy{}.with("0067",true);mixed[2].constants[1]={2,0};mixed[2].constants[3]={2,0};
  auto pipeline=ComputeExecutor::sliced_pipeline(mixed);check(pipeline && pipeline->size()==4);
  for(unsigned i=0;i<4;++i){check((*pipeline)[i].size()==(i==1 || i==2?2u:1u));near(Number((*pipeline)[i][0]),Number(i==2?Complex{6,2}:Complex{3,1}));if(i==1 || i==2)near(Number((*pipeline)[i][1]),Number(i==2?Complex{4,-2}:Complex{2,-1}));}
  ComputeExecutor::select(saved);
 }
 for(bool adaptive:{true,false,true})for(bool owner:{false,true})for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0099",adaptive).with("0065",enabled).with("0168",owner);
  webgpu_detail::ConditioningWorkQueue queue(9,policy);queue.cpu_timing(8);queue.gpu_timing(4,4);
  check(queue.take_cpu(true)==std::pair<std::size_t,std::size_t>{0,1});
  check(queue.take_cpu(false)==std::pair<std::size_t,std::size_t>{1,2});
  check(queue.take_cpu(false)==(enabled?std::pair<std::size_t,std::size_t>{9,9}:std::pair<std::size_t,std::size_t>{2,3}));
  auto rest=queue.take(9);check(rest.first==(enabled?2u:3u) && rest.second==9);
  webgpu_detail::ConditioningWorkQueue unmeasured(2,policy);unmeasured.cpu_timing(100);unmeasured.gpu_timing(0,1);check(unmeasured.take_cpu(false).first==0);unmeasured.cancel();check(unmeasured.take_cpu(true).first==2);
  webgpu_detail::ConditioningWorkQueue concurrent(256,policy);concurrent.cpu_timing(1000);concurrent.gpu_timing(1,1);
  std::array<std::atomic<unsigned>,256> visits{};
  auto cpu=[&]{bool first=true;for(;;){auto [begin,end]=concurrent.take_cpu(first);if(begin==end)break;first=false;for(auto i=begin;i<end;++i)++visits[i];}};
  std::thread a(cpu),b(cpu),gpu([&]{for(;;){auto [begin,end]=concurrent.take(7);if(begin==end)break;for(auto i=begin;i<end;++i)++visits[i];}});a.join();b.join();gpu.join();for(auto& count:visits)check(count.load()==1);
  ConditionedComputeGraph graph;graph.optimizations=policy;graph.cells=1;graph.cut_count=6;graph.constants={{Real(0.75),Real(0.25)}};
  ConditionedInput input;input.size=1;input.constant_size=1;input.projection={{0},{0}};graph.inputs={input};graph.roots={0};
  check(webgpu_detail::HybridConditioning::workers(graph,0)==0);
  const auto workers=webgpu_detail::HybridConditioning::workers(graph,64);

  webgpu_detail::ConditioningWorkQueue all(64,policy);
  auto actual=webgpu_detail::HybridConditioning::run(graph,{0},{},[](std::size_t ordinal){return webgpu_detail::ConditioningLane{std::uint32_t(ordinal),0,0};},all,std::max<std::size_t>(1,workers));
  check(actual.lanes==64 && actual.sums.size()==1);
  near(Number(Complex{std::ldexp(actual.sums[0].value.real,int(actual.sums[0].exponent)),std::ldexp(actual.sums[0].value.imag,int(actual.sums[0].exponent))}),Number(Complex{48,16}));
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=5;graph.cut_count=2;
  graph.constants={{Real(0.75),Real(0.25)},{2,0},{3,0}};
  for(unsigned i=0;i<3;++i){ConditionedInput input;input.size=1;input.constant_size=1;input.output=i;input.constant=i;input.projection={{0},{0}};graph.inputs.push_back(input);graph.roots.push_back(i);}
  ConditionedStep first;first.output=3;first.size=1;first.inputs={{0,{{0,0},{0}}},{1,{{0,0},{0}}}};
  ConditionedStep second;second.output=4;second.size=1;second.inputs={{3,{{0,0},{0}}},{2,{{0,0},{0}}}};
  graph.steps={first,second};graph.roots={4};
  std::size_t fused_dispatches=0;
  for(bool scratch:{true,false})for(bool enabled:{true,false,true}){
   graph.optimizations=optimization::Policy{}.with("0091",enabled).with("0067",scratch);
   // Change constants to invalidate warm slot contents on every submission.
   graph.constants[1].real+=1;
   auto before=ComputeExecutor::statistics();auto result=ComputeExecutor::sliced(graph);auto after=ComputeExecutor::statistics();
   check(bool(result));near(Number(*result),Number(Complex{36*graph.constants[1].real,12*graph.constants[1].real}));
   auto dispatches=after.dispatches-before.dispatches;
   if(enabled)fused_dispatches=dispatches;else check(dispatches==fused_dispatches+4);
  }
  graph.key_count=3;graph.constants={{Real(0.75),Real(0.25)},{2,0},{3,0},{5,0}};
  for(bool adaptive:{true,false,true})for(bool share:{true,false,true})for(bool memo:{false,true})for(bool uniform:{false,true}){
   graph.optimizations=optimization::Policy{}.with("0099",adaptive).with("0147",share).with("0095",memo).with("0098",uniform);
   for(bool changed:{false,true,false}){
    graph.constant_rows={0,1,2,0,3,2,0,changed?3u:1u,2};
    auto values=ComputeExecutor::sliced_many(graph);check(values && values->size()==3);
    near(Number((*values)[0]),Number(Complex{72,24}));near(Number((*values)[1]),Number(Complex{180,60}));
    near(Number((*values)[2]),Number(changed?Complex{180,60}:Complex{72,24}));
   }
  }
  ComputeExecutor::select(saved);
  optimization::GpuMetadataScratch storage;auto retained=storage.acquire({});
  std::vector<unsigned> sizes{1,128,129,1,1,1},modes{0,0,0,2,0,0};std::vector<bool> uniform(6,false);
  for(bool enabled:{true,false,true}){
   auto policy=optimization::Policy{}.with("0091",enabled);
   const auto& blocks=retained->blocks({42},sizes,modes,uniform,policy);
   check(blocks.size()==(enabled?4u:6u));
   if(enabled){check(blocks[0]==std::pair<unsigned,unsigned>{0,2});check(blocks[2]==std::pair<unsigned,unsigned>{3,4});}
  }
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=1;graph.cut_count=3;graph.key_count=2;
  ConditionedInput input;input.size=1;input.constant_size=2;input.projection={{0},{0}};input.cuts={{0,0}};
  graph.inputs={input};graph.roots={0};graph.constants={{1,1},{2,-1},{3,2},{4,-2}};
  for(bool enabled:{true,false,true}){
   graph.optimizations=optimization::Policy{}.with("0095",enabled);
   for(unsigned repeat=0;repeat<2;++repeat){
    auto before=ComputeExecutor::statistics();auto values=ComputeExecutor::sliced_many(graph);auto after=ComputeExecutor::statistics();
    check(values && values->size()==2);near(Number((*values)[0]),Number(Complex{12,0}));near(Number((*values)[1]),Number(Complex{28,0}));
    check(enabled?after.sliced_cache_hits>before.sliced_cache_hits:after.sliced_cache_hits==before.sliced_cache_hits);
    if(!enabled)check(after.sliced_retained_bytes==0);
   }
  }
  // A single key and a small varying node use lane-local mode 1, not a full table.
  auto scalar=graph;scalar.key_count=1;scalar.constants.resize(2);
  for(bool enabled:{false,true,false}){
   scalar.optimizations=optimization::Policy{}.with("0095",enabled);
   auto cold=ComputeExecutor::sliced(scalar);check(bool(cold));near(Number(*cold),Number(Complex{12,0}));
   const auto before=ComputeExecutor::statistics();auto warm=ComputeExecutor::sliced(scalar);const auto after=ComputeExecutor::statistics();
   check(bool(warm));near(Number(*warm),Number(Complex{12,0}));
   check(enabled?after.sliced_cache_hits>before.sliced_cache_hits:after.sliced_cache_hits==before.sliced_cache_hits);
  }
  graph.constants[0]={2,1};graph.constants[2]={4,2};
  for(bool enabled:{false,true}){graph.optimizations=optimization::Policy{}.with("0095",enabled);auto values=ComputeExecutor::sliced_many(graph);check(bool(values));near(Number((*values)[0]),Number(Complex{16,0}));near(Number((*values)[1]),Number(Complex{32,0}));}
  ComputeExecutor::select(saved);
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=1;graph.cut_count=2;graph.key_count=3;
  ConditionedInput input;input.size=1;input.constant_size=1;input.projection={{0},{0}};graph.inputs={input};graph.roots={0};
  graph.constants={{1,1},{2,-1},{1,1}};
  for(bool indexed:{false,true})for(bool memo:{false,true})for(bool enabled:{true,false,true}){
   graph.constant_rows=indexed?std::vector<std::uint32_t>{0,1,0}:std::vector<std::uint32_t>{};
   graph.optimizations=optimization::Policy{}.with("0097",enabled).with("0095",memo);
   const auto before=ComputeExecutor::statistics();auto values=ComputeExecutor::sliced_many(graph);const auto after=ComputeExecutor::statistics();
   check(values && values->size()==3);near(Number((*values)[0]),Number(Complex{4,4}));near(Number((*values)[1]),Number(Complex{8,-4}));near(Number((*values)[2]),Number(Complex{4,4}));
   check(after.sliced_queries-before.sliced_queries==(enabled?1u:3u));
  }
  std::vector<ConditionedComputeGraph> mixed(5,graph);
  for(unsigned i=0;i<mixed.size();++i)mixed[i].optimizations=optimization::Policy{}.with("0097",i%2==0);
  auto values=ComputeExecutor::sliced_pipeline(mixed);check(values && values->size()==5);
  for(const auto& row:*values){check(row.size()==3);near(Number(row[0]),Number(Complex{4,4}));near(Number(row[1]),Number(Complex{8,-4}));near(Number(row[2]),Number(Complex{4,4}));}
  auto invalid=graph;invalid.optimizations=optimization::Policy{}.with("0097",false);invalid.constant_rows={0};
  bool rejected=false;try{ComputeExecutor::sliced_many(invalid);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
  check(bool(ComputeExecutor::sliced_many(graph)));
  ComputeExecutor::select(saved);
 }
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0063",enabled);
  optimization::GpuInflightWindow window(policy,100,2);ComputeStatistics stats;unsigned waits=0;
  check(window.submitted(20,false,stats,[&]{++waits;})==!enabled);
  check(window.submitted(20,false,stats,[&]{++waits;}));check(waits==(enabled?1u:2u));
  check(window.submitted(100,false,stats,[&]{++waits;}));
  check(!window.submitted(1,true,stats,[&]{++waits;}));
  std::vector<ConditionedComputeGraph> graphs(5);for(auto& graph:graphs)graph.optimizations=policy;
  std::array<bool,2> busy{};std::array<unsigned,2> ids{};unsigned next=0,live=0,peak=0;
  auto submit=[&](const auto&,std::size_t slot){check(!busy[slot]);busy[slot]=true;ids[slot]=next++;peak=std::max(peak,++live);};
  auto collect=[&](std::size_t slot){check(busy[slot]);busy[slot]=false;--live;return std::vector<Complex>{{Real(ids[slot]),0}};};
  auto values=optimization::GpuInflightWindow::execute(graphs,2,stats,submit,collect,[]{throw std::runtime_error("unexpected drain");});
  check(peak==(enabled?2u:1u) && live==0);for(unsigned i=0;i<5;++i)check(values[i][0].real==Real(i));
  bool drained=false,failed=false;
  try{optimization::GpuInflightWindow::execute(graphs,2,stats,[](const auto&,std::size_t){throw std::runtime_error("submit failed");},collect,[&]{drained=true;});}catch(const std::runtime_error&){failed=true;}check(drained && failed);
  drained=false;failed=false;busy={};live=0;next=0;
  try{optimization::GpuInflightWindow::execute(graphs,2,stats,submit,[](std::size_t)->std::vector<Complex>{throw std::runtime_error("collect failed");},[&]{drained=true;busy={};live=0;});}catch(const std::runtime_error&){failed=true;}check(drained && failed && live==0);
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=65;graph.cut_count=2;graph.constants.resize(65,Complex{1,0});
  for(unsigned i=0;i<65;++i){ConditionedInput input;input.output=i;input.size=1;input.constant=i;input.constant_size=1;input.projection={{0},{0}};graph.inputs.push_back(input);graph.roots.push_back(i);}
  std::uint64_t serial_waits=0;
  for(bool enabled:{false,true,false}){
   graph.optimizations=optimization::Policy{}.with("0063",enabled).with("0091",false).with("0095",false).with("0098",false);
   const auto before=ComputeExecutor::statistics();auto result=ComputeExecutor::sliced(graph);const auto after=ComputeExecutor::statistics();
   check(bool(result));near(Number(*result),Number(4));
   const auto waits=after.sliced_submission_waits-before.sliced_submission_waits;
   if(!enabled)serial_waits=waits;else check(waits<serial_waits);
  }
  std::vector<ConditionedComputeGraph> graphs(5,graph);
  for(unsigned i=0;i<graphs.size();++i){graphs[i].optimizations=graphs[i].optimizations.with("0063",i%2==0);graphs[i].constants[0]={Real(i+1),0};}
  auto values=ComputeExecutor::sliced_pipeline(graphs);check(values && values->size()==5);
  for(unsigned i=0;i<5;++i)near(Number((*values)[i][0]),Number(4*(i+1)));
  ComputeExecutor::select(saved);
 }
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0094",enabled);
  optimization::GpuDemand demand(policy,2,16,8,1,false,256);
  check(demand.batch==2 && demand.arena_bytes()==(enabled?32u:256u));
  check(demand.cache_bytes(64)==(enabled?64u:256u));
  std::array<std::uint64_t,3> bytes{};demand.reserve(64,16,[&](unsigned kind,std::uint64_t size){bytes[kind]=size;});
  check(bytes[0]==demand.cache_bytes(64) && bytes[1]==demand.arena_bytes() && bytes[2]==16);
  optimization::GpuDemand metadata(policy,100,16,60,1,true,256);check(metadata.batch==1 && metadata.arena_bytes()==16);
  for(bool bad_meta:{false,true}){bool rejected=false;try{optimization::GpuDemand invalid(policy,1,bad_meta?16:512,bad_meta?64:8,1,false,256);}catch(const GpuUnavailable&){rejected=true;}check(rejected);}
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  ConditionedComputeGraph graph;graph.cells=1;graph.cut_count=2;graph.constants={{Real(0.75),Real(0.25)}};
  ConditionedInput input;input.size=1;input.constant_size=1;input.projection={{0},{0}};graph.inputs={input};graph.roots={0};
  for(bool enabled:{true,false,true}){
   graph.optimizations=optimization::Policy{}.with("0094",enabled);
   auto value=ComputeExecutor::sliced(graph);check(bool(value));near(Number(*value),Number(Complex{3,1}));
   auto stats=ComputeExecutor::statistics();check(enabled?stats.sliced_arena_bytes==64:stats.sliced_arena_bytes>64);
  }
  ComputeExecutor::select(saved);
 }
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0066",enabled);
  optimization::DeviceBufferBudget budget(policy);const std::size_t mib=1024*1024;
  check(budget.limit(512*mib)==(enabled?512u:128u)*mib);check(budget.limit(64*mib)==64*mib);
  check(budget.allowance(32*mib,ComputeBackend::gpu,false,512*mib)==(enabled?256u:32u)*mib);
  check(budget.allowance(32*mib,ComputeBackend::gpu,true,512*mib)==32*mib);
  check(budget.allowance(32*mib,ComputeBackend::hybrid,false,512*mib)==32*mib);
  check(budget.fits(12*mib,256*mib,ComputeBackend::gpu,512*mib)==enabled);
  check(budget.fits(12*mib,256*mib,ComputeBackend::cpu,512*mib));
  check(budget.phase_chunk(64*mib,512*mib,nullptr)==(enabled?64u:16u)*mib);
  check(budget.phase_chunk(64*mib,512*mib,"1")==mib/sizeof(Complex));
  check(budget.dense_fits(24*mib,1,1,512*mib)==enabled);
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  DenseComputeJob job;job.dimension=2;job.values={{1,1},{2,-1}};job.offsets={0};job.projections={0,1};
  auto dense=ComputeExecutor::dense(std::span(&job,1),policy);check(dense && dense->size()==1);near(Number((*dense)[0][0]),Number(3));
  std::array<std::array<Complex,2>,1> input;input[0]={Complex{1,0},Complex{2,0}};
  PhaseComputeLayer layer;layer.output.push_back({Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}});
  auto phase=ComputeExecutor::phase_layers(input,std::span(&layer,1), {},false,policy);check(phase && phase->size()==2);near(Number((*phase)[0]),Number(1));near(Number((*phase)[1]),Number(2));
  ComputeExecutor::select(saved);
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  for(unsigned qubits:{1u,70u}){
  std::vector<std::uint32_t> topology;for(unsigned bit=0;bit<qubits;++bit){topology.push_back(bit==qubits-1?2:0);topology.push_back(0);topology.push_back(0);}
  std::vector<Real> probabilities{0,1,0,Real(0.3)};
  std::map<Integer,Integer> expected;
  std::uint64_t compact_bytes=0;
  for(bool enabled:{true,false,true}){
   auto policy=optimization::Policy{}.with("0062",enabled);
   const auto before=ComputeExecutor::statistics();auto rows=ComputeExecutor::sample_table(qubits,topology,probabilities,{},4099,true,std::uint64_t(123),true,policy);const auto after=ComputeExecutor::statistics();
   check(bool(rows));std::map<Integer,Integer> counts;optimization::GpuHistogram::merge(*rows,qubits,counts);
   check(counts.size()==2 && counts[0]+counts[Integer(1)<<(qubits-1)]==4099);
   if(expected.empty())expected=counts;else check(counts==expected);
   check(rows->size()==(enabled?2u:4099u)*((qubits+31)/32+1));
   auto bytes=after.download_bytes-before.download_bytes;if(enabled)compact_bytes=bytes;else check(bytes>compact_bytes);
   optimization::GpuHistogram small(policy,true,2047);check(!small.compact && small.slots==0);
  }
  const auto before_host=ComputeExecutor::statistics();
  auto host=ComputeExecutor::sample_table(qubits,topology,probabilities,{},4099,true,std::uint64_t(123),true,optimization::Policy{}.with("0172",false));
  check(bool(host));std::map<Integer,Integer> host_counts;optimization::GpuHistogram::merge(*host,qubits,host_counts);check(host_counts==expected);
  check(ComputeExecutor::statistics().dispatches==before_host.dispatches);
  }
  ComputeExecutor::select(saved);
 }
 {
  const auto saved=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::webgpu);
  // Bit 1 is forced high; bit 0 depends on that prefix. Non-indexed draws skip bit 1.
  std::vector<std::uint32_t> topology{2,1,6,0,0,0,1};std::vector<Real> probabilities{0,0,0,0,Real(0.2),Real(0.8)};
  std::vector<Real> random(4099*2);for(unsigned i=0;i<random.size();++i)random[i]=Real(i%17)/17;
  for(bool indexed:{false,true})for(bool seeded:{false,true}){
   std::optional<std::vector<std::uint32_t>> expected;
   for(bool enabled:{true,false,true}){
    auto policy=optimization::Policy{}.with("0172",enabled);
    const auto before=ComputeExecutor::statistics();auto actual=ComputeExecutor::sample_table(2,topology,probabilities,seeded?std::span<const Real>{}:std::span<const Real>(random),4099,indexed,seeded?std::optional<std::uint64_t>(UINT64_MAX):std::nullopt,false,policy);auto after=ComputeExecutor::statistics();
    check(bool(actual));if(expected)check(*actual==*expected);else expected=actual;
    check(after.dispatches-before.dispatches==(enabled?1u:0u));
    if(enabled && seeded){auto warm=ComputeExecutor::sample_table(2,topology,probabilities,{},4099,indexed,std::uint64_t(UINT64_MAX),false,policy);check(warm && *warm==*actual);check(ComputeExecutor::statistics().upload_bytes==after.upload_bytes);}
   }
  }
  for(bool histogram:{false,true}){
   auto policy=optimization::Policy{}.with("0172",false).with("0062",histogram);
   auto rows=ComputeExecutor::sample_table(2,topology,probabilities,{},4099,true,std::uint64_t(0),true,policy);
   auto device=ComputeExecutor::sample_table(2,topology,probabilities,{},4099,true,std::uint64_t(0),true,optimization::Policy{}.with("0062",histogram));
   check(rows && device);std::map<Integer,Integer> a,b;optimization::GpuHistogram::merge(*rows,2,a);optimization::GpuHistogram::merge(*device,2,b);check(a==b);
  }
  ComputeExecutor::select(saved);
 }
 std::cout<<"cut exchange: actual ON exchange/OFF preservation, enumeration oracle, session reuse, recovery fixed point and arena rejection passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
