#include "carrier/representation/deferred/back/local_matrix.hpp"
#include "carrier/common/numeric/float_lanes.hpp"
#include <atomic>
#include <bit>
#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#include "carrier/contraction/deferred/back/split-projection/strategy.hpp"
#include "../../src/contraction/individual/back/soa/strategy.hpp"
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool value,std::source_location l=std::source_location::current()){if(!value)throw std::runtime_error("SoA check at "+std::to_string(l.line()));}
Number oracle(const std::vector<AdaptiveFactor>& row){Number sum;for(unsigned key=0;key<8;++key){Number value=1;for(const auto& f:row)value=value*f.at(key);sum=sum+value;}return sum;}
int main(){try {
 for(bool separated:{true,false,true}) for(unsigned lanes:{4,8,16}) {
  ContractionPlan::FloatSession session(Policy{}.with("0080",separated));
  std::vector<std::vector<AdaptiveFactor>> rows;
  for(unsigned lane=0;lane<lanes;++lane) {
   const int shift=lane%2?25:-25;
   const Number coefficient=Real(std::ldexp(Real(1),shift));
   AdaptiveFactor f(Factor{{0},{{0,coefficient},{1,coefficient}}});
   rows.push_back({f,f});
  }
  for(unsigned repeat=0;repeat<2;++repeat) {
   ContractionPlan::FloatBatchStats stats;
   auto result=ContractionPlan::floating_batch(rows,1<<20,&session,&stats);
   check(result && stats.soa_width==lanes && stats.scalar_keys==0);
   for(unsigned lane=0;lane<lanes;++lane) {
    const int shift=lane%2?25:-25;
    check((*result)[lane]==Number(Real(std::ldexp(Real(1),2*shift+1))));
   }
  }
 }

 {
  const Integer huge=Integer(1)<<140;
  LocalMatrix original(std::vector<Number>{Number(huge),Number(Complex{Real(0.5),-Real(0.25)}),0,1});
  for(bool share:{true,false,true}) {
   auto owner=original.with_sharing(share);auto copy=owner;
   check(copy.sharing()==share && owner==copy);
   check((&owner.values()==&copy.values())==share);
   if(!share)check(&owner.values()!=&original.values());
   copy[0]=7;check(owner.values()[0]==Number(huge));check(original.values()[0]==Number(huge));
   check(&copy.values()!=&owner.values());
   LocalMatrix assigned(std::vector<Number>{9});assigned=owner;
   check(assigned.sharing()==share && assigned==owner);
   check((&assigned.values()==&owner.values())==share);
   assigned.assign(2,3);check(owner.size()==4 && assigned.size()==2);
   assigned=std::vector<Number>{4};check(assigned.sharing()==share);
   auto restored=owner.with_sharing(true);auto shared_again=restored;
   check(&restored.values()==&shared_again.values());
  }
  std::vector<std::future<bool>> jobs;
  for(unsigned i=0;i<8;++i)jobs.push_back(std::async(std::launch::async,[&,i]{auto copy=original.with_sharing(i%2==0);auto next=copy;next[0]=Number(i);return copy.values()[0]==Number(huge);}));
  for(auto& job:jobs)check(job.get());
 }

 {
  IsaProbeCache<unsigned> cache;unsigned calls=0;
  auto probe=[&]{return ++calls;};
  check(cache.get(false,probe)==1);check(cache.get(true,probe)==2);
  check(cache.get(true,probe)==2);check(cache.get(false,probe)==3);
  check(cache.get(true,probe)==2 && calls==3);
  IsaProbeCache<unsigned> concurrent;std::atomic<unsigned> probes=0;
  std::vector<std::future<unsigned>> jobs;
  for(unsigned i=0;i<8;++i)jobs.push_back(std::async(std::launch::async,[&]{return concurrent.get(true,[&]{return ++probes;});}));
  for(auto& job:jobs)check(job.get()==1);check(probes==1);
 }
 auto packed=[]<std::size_t Width>() {
  using Lanes=FloatBatchLanes<Width>;Lanes a,b;
  for(unsigned i=0;i<Width;++i){a.real[i]=Real(i+1)/4;a.imag[i]=-Real(i)/8;b.real[i]=Real(i+2)/8;b.imag[i]=Real(i%3)/16;}
  a.real[0]=0;a.imag[0]=-Real(0);a.real[1]=1;a.imag[1]=0;b.imag[1]=-Real(0);
  auto reference=Lanes::multiply(a,b,true);
  for(bool cached:{true,false,true}){
   const auto value=Lanes::multiply(a,b,cached);
   for(unsigned i=0;i<Width;++i){check(std::bit_cast<unsigned>(value.real[i])==std::bit_cast<unsigned>(reference.real[i]));check(std::bit_cast<unsigned>(value.imag[i])==std::bit_cast<unsigned>(reference.imag[i]));}
   check(Lanes::preferred(cached)==Lanes::preferred(true));
  }
 };
 packed.template operator()<4>();packed.template operator()<8>();packed.template operator()<16>();

 for(bool enabled:{false,true}) {
  struct Probe {unsigned calls=0;int total=0;void observe(int x){++calls;total+=x;}};
  Probe p;const std::vector<int> values{1,2,3};OutputFacts collector(enabled);
  for(auto v:values)collector.write(p,v);
  check(p.calls==(enabled?3:0));collector.finish(p,values);check(p.calls==3 && p.total==6);
 }

 for(unsigned width:{0,1,10,11,12,16,24}) {
  std::vector<Integer> domain,target;
  for(unsigned i=0;i<width;++i){domain.push_back((Integer(1)<<100)+i);if(i%3!=1)target.push_back(domain.back());}
  // Target axes outside the domain are supplied separately by slice assignments.
  target.insert(target.begin(),Integer(-1));
  for(bool split:{false,true}) {
   auto plan=split_projection(Policy{}.with("0171",split)).execute({domain,target});
   check(plan.low.empty()!=split);check(plan.masks.empty()==split || width==0);
   if(split){check(plan.low.size()==(std::size_t(1)<<std::min(width,11u)));check(plan.high.size()==(std::size_t(1)<<(width>11?width-11:0)));}
   const std::size_t limit=std::size_t(1)<<width;
   for(std::size_t step=0;step<std::min(limit,std::size_t(8192));++step){
    const auto key=width<=12?step:(step*7919)&(limit-1);
    std::size_t expected=0;
    for(std::size_t j=0;j<target.size();++j)for(std::size_t i=0;i<domain.size();++i)
     if(target[j]==domain[i] && (key&(std::size_t(1)<<i)))expected|=std::size_t(1)<<j;
    check(plan.at(key)==expected);
   }
  }
 }
 for(bool parallel:{true,false,true})for(bool adaptive:{true,false,true})for(std::size_t budget:{std::size_t(0),std::size_t(1)<<20}) {
  ContractionPlan::FloatSession session(Policy{}.with("0023",parallel).with("0099",adaptive));
  check(session.optimizations().enabled("0099")==adaptive);
  std::vector<std::vector<AdaptiveFactor>> batches;
  for(unsigned lane=0;lane<5;++lane){
   Factor a{{0,1,2},{}},b{{0,1,2},{}};
   for(unsigned k=0;k<8;++k){a.entries.emplace(k,Number(Complex{Real(k+1)/4,Real(lane+1)/8}));b.entries.emplace(k,Number(Real(k+2)/8));}
   batches.push_back({AdaptiveFactor(a),AdaptiveFactor(b)});
  }
  for(unsigned repeat=0;repeat<3;++repeat){
   ContractionPlan::FloatStats stats;
   auto scalar=ContractionPlan::floating_sum(batches.front(),1,budget,&stats,&session,nullptr,false);
   check(scalar && *scalar==oracle(batches.front()));check(stats.cuts>0);
   if(repeat)check(stats.reused_plan);
   auto result=ContractionPlan::floating_batch(batches,budget,&session);
   check(result && result->size()==batches.size());
   for(unsigned lane=0;lane<batches.size();++lane)check((*result)[lane]==oracle(batches[lane]));
   // Keep topology, change values: both cached execution plans must see the update.
   for(auto& row:batches){Factor replacement{{0,1,2},{}};for(unsigned k=0;k<8;++k)replacement.entries.emplace(k,Number(Real(k+repeat+3)/8));row.back()=AdaptiveFactor(replacement);}
  }
 }
 for(bool collect:{false,true})for(bool split:{false,true}) {
  ContractionPlan::FloatSession session(Policy{}.with("0171",split).with("0161",collect));
  std::vector<AdaptiveFactor> inputs;
  for(unsigned j=0;j<2;++j){Factor f{{0,1,2},{}};for(unsigned k=0;k<8;++k)f.entries.emplace(k,Number(Complex{Real(k+j+1)/8,Real(j+1)/16}));inputs.emplace_back(f);}
  for(unsigned repeat=0;repeat<2;++repeat){
   ContractionPlan::FloatStats stats;
   auto result=ContractionPlan::floating_sum(inputs,1,1<<20,&stats,&session,nullptr,false);
   check(bool(result));check(*result==oracle(inputs));check(stats.cuts>0);
   if(repeat)check(stats.reused_plan);
  }
 }
 for(bool separated:{true,false,true})for(bool collect:{false,true})for(bool split:{false,true})for(bool cache_isa:{false,true})for(bool enabled:{false,true})for(bool fuse:{false,true}) {
  auto policy=Policy{}.with("0080",separated).with("0055",cache_isa).with("0161",collect).with("0171",split).with("0079",enabled).with("0158",fuse);check((dynamic_cast<const SoaBatch*>(&batch_strategy(policy))!=nullptr)==enabled);
  ContractionPlan::FloatSession session(policy);
  for(unsigned lanes:{1,4,5,8,9,16}) {
   std::vector<std::vector<AdaptiveFactor>> batches;
   for(unsigned lane=0;lane<lanes;++lane){Factor a{{0,1,2},{}},b{{0,1,2},{}};for(unsigned k=0;k<8;++k){a.entries.emplace(k,Number(Complex{Real(k+1)/4,Real(lane)/8}));b.entries.emplace(k,Number(Real(k+2)/8));}batches.push_back({AdaptiveFactor(a),AdaptiveFactor(b)});}
   ContractionPlan::FloatBatchStats stats;auto result=ContractionPlan::floating_batch(batches,1<<20,&session,&stats);check(bool(result) && result->size()==lanes);
   check(stats.soa_width==(enabled?(lanes<=4?4:lanes<=8?8:16):0));check(stats.scalar_keys==(enabled?0:lanes));
   for(unsigned i=0;i<lanes;++i)check((*result)[i]==oracle(batches[i]));
   auto warm=ContractionPlan::floating_batch(batches,1<<20,&session);check(warm==result);
   Factor changed{{0,1,2},{}};for(unsigned k=0;k<8;++k)changed.entries.emplace(k,Number(Real(k+3)/8));batches.back()[1]=AdaptiveFactor(changed);
   auto updated=ContractionPlan::floating_batch(batches,1<<20,&session);check(bool(updated));for(unsigned i=0;i<lanes;++i)check((*updated)[i]==oracle(batches[i]));
   auto task=std::async(std::launch::async,[&]{return ContractionPlan::floating_batch(batches,1<<20,&session);});check(task.get()==updated);
   check(!ContractionPlan::floating_batch(batches,1,&session));
   auto bad=batches;if(bad.size()==1)bad.push_back(bad.front());bad.back().push_back(bad.back().front());check(!ContractionPlan::floating_batch(bad,1<<20,&session));
  }
  check(ContractionPlan::floating_batch({},1<<20,&session)->empty());
  bool threw=false;try{ContractionPlan::floating_batch(std::vector<std::vector<AdaptiveFactor>>(17),1<<20,&session);}catch(const std::invalid_argument&){threw=true;}check(threw);
  std::vector<std::vector<AdaptiveFactor>> exact{{AdaptiveFactor(Factor{{0},{{0,Number(Integer(1)<<100)},{1,2}}})}};check(!ContractionPlan::floating_batch(exact,1<<20,&session));
 }
 std::cout<<"SoA/scalar: actual 4/8/16 lanes versus scalar keys, fusion combinations, independent complex oracle, cache invalidation, concurrent session, budgets and exact fallback passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
