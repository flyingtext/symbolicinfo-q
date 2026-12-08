#include "../../src/contraction/deferred/back/result-lru-budget/proxy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("result memo check at "+std::to_string(l.line()));}
int main(){try {
 struct Item {unsigned key,output;std::size_t units,hash;};
 for(bool hashed:{false,true}) {
  auto store=lru_store<Item>(hashed);check((dynamic_cast<HashedLru<Item>*>(store.get())!=nullptr)==hashed);
  store->push({1,101,11,7});store->push({2,102,12,7});store->push({3,103,13,8});
  unsigned probes=0;check(!store->find(99,[&](const Item&){++probes;return false;}));check(probes==(hashed?0:3));
  check(store->find(7,[](const Item& item){return item.key==2;})==102);
  check(store->remove_oldest()==11);check(store->remove_oldest()==13);check(store->remove_oldest()==12);check(store->size()==0);
 }
 for(bool hashed:{false,true}) {

 const AdaptiveFactor input(Factor{{0},{{0,2},{1,3}}}),output(Factor{{},{{0,5}}});const std::vector<AdaptiveFactor> inputs{input};
 const std::size_t cost=input.units()+output.units()+2;
 const RepresentationPolicy on{false,false,0,4,Policy{}.with("0134",hashed).with("0050",true)},off{false,false,0,4,Policy{}.with("0134",hashed).with("0050",false)};
 ResultMemo memo(2*cost);check(!memo.find(0,on,inputs));memo.put(0,on,inputs,output);memo.put(1,on,inputs,output);check(memo.size()==2 && memo.stored_units()==2*cost);
 check(memo.find(0,on,inputs)->at(0)==Number(5));memo.put(2,on,inputs,output);check(!memo.find(1,on,inputs) && memo.find(0,on,inputs) && memo.find(2,on,inputs));
 check(!memo.find(0,off,inputs));memo.put(3,off,inputs,output);check(memo.size()==2 && memo.stored_units()==2*cost);
 auto changed=on;changed.optimizations=on.optimizations.with("0000",false);check(!memo.find(0,changed,inputs));
 std::vector<AdaptiveFactor> equal{AdaptiveFactor(Factor{{0},{{0,2},{1,3}}})};check(!memo.find(0,on,equal));
 ResultMemo small(cost-1),zero(0);small.put(0,on,inputs,output);zero.put(0,on,inputs,output);check(small.size()==0 && zero.size()==0);
 ResultMemo concurrent(2*cost);std::vector<std::future<void>> tasks;
 for(unsigned i=0;i<4;++i)tasks.push_back(std::async(std::launch::async,[&]{for(unsigned k=0;k<20;++k){concurrent.put(0,on,inputs,output);check(concurrent.find(0,on,inputs)->at(0)==Number(5));}}));for(auto& task:tasks)task.get();check(concurrent.size()==1 && concurrent.stored_units()==cost);
 // Sparse input support avoids the separate DenseProgram result cache.
 const std::vector<AdaptiveFactor> factors{AdaptiveFactor(Factor{{0,1,2},{{0,2},{7,3}}}),AdaptiveFactor(Factor{{1,2},{{0,4},{3,5}}})};
 auto plan=ContractionPlan::compile({{0,1,2},{1,2}});
 for(const auto& policy:{on,off,on,changed}) {auto result=plan.execute(factors,policy);Number actual=1;for(const auto& f:result)actual=actual*f.at(0);check(actual==Number(23));}
 auto switched=on;switched.optimizations=on.optimizations.with("0134",!hashed);
 check(!memo.find(0,switched,inputs) && memo.size()==0 && memo.stored_units()==0);
 memo.put(0,switched,inputs,output);check(memo.find(0,switched,inputs)->at(0)==Number(5));
 check(!memo.find(0,on,inputs) && memo.size()==0);
 }
 std::cout<<"hash/linear memo: forced hash collisions, probe counts, storage mode switch, LRU eviction, budget admission, disabled lookup/store, full policy and input identity, concurrent publication and actual sparse contraction passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
