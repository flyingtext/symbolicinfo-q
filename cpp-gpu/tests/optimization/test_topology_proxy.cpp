#include "../../src/contraction/deferred/back/topology-plan-cache/proxy.hpp"
#include <atomic>
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool ok,std::source_location where=std::source_location::current()){
    if(!ok)throw std::runtime_error("topology proxy check at line "+std::to_string(where.line()));
}
int main(){try {
    const Integer axis=(Integer(1)<<140)+3;
    const ContractionPlan::Scopes source{{axis},{axis}};
    const std::set<Integer> retained{};
    TopologyRequest request{source,retained,8,true,{}};
    CachedTopology cache(1024*1024);DirectTopology direct;
    std::atomic<unsigned> calls=0;
    auto compile=[&] {++calls;return TopologyBuild{std::make_shared<const ContractionPlan>(ContractionPlan::preview(source)),128};};
    const auto first=topology_query(Policy{}.with("0047",true),cache).get(request,compile);check(calls==1);
    check(cache.get(request,compile)==first && calls==1);
    const auto a=topology_query(Policy{}.with("0047",false),cache).get(request,compile),b=direct.get(request,compile);
    check(a!=b && calls==3);
    // Deliberate same hash bucket with differing immutable policy choices.
    request.policy=Policy{}.with("0000",false);cache.get(request,compile);check(calls==4);
    request.policy=Policy{}.with("0000",true);cache.get(request,compile);check(calls==5);
    cache.get(request,compile);check(calls==5);
    request.limit=9;cache.get(request,compile);check(calls==6);
    request.full=false;cache.get(request,compile);check(calls==7);
    const std::set<Integer> pinned{axis};cache.get({source,pinned,9,false,request.policy},compile);check(calls==8);
    const ContractionPlan::Scopes changed{{axis+1},{axis+1}};
    cache.get({changed,retained,9,false,request.policy},compile);check(calls==9);
    std::vector<std::future<std::shared_ptr<const ContractionPlan>>> futures;
    for(unsigned i=0;i<12;++i)futures.push_back(std::async(std::launch::async,[&]{return cache.get(request,compile);}));
    for(auto& f:futures)check(bool(f.get()));check(calls==9);
    CachedTopology small(0);small.get(request,compile);small.get(request,compile);check(calls==11);
    // LRU eviction retains ownership for callers; no numeric results are shared.
    for(unsigned i=0;i<260;++i) {
        ContractionPlan::Scopes next{{axis+100+i}};
        cache.get({next,retained,8,true,{}},compile);
    }
    const auto before=calls.load();
    // Request contains references, so rebuild the original aggregate for lookup.
    cache.get({source,retained,8,true,{}},compile);check(calls==before+1);
    std::vector<AdaptiveFactor> values{AdaptiveFactor(Factor{{axis},{{0,2},{1,3}}}),AdaptiveFactor(Factor{{axis},{{0,5},{1,7}}})};
    auto output=first->execute(values,{});check(output[0].at(0)==Number(31));
    values[1]=AdaptiveFactor(Factor{{axis},{{0,11},{1,13}}});
    output=first->execute(values,{});check(output[0].at(0)==Number(61));
    CachedTopology recovering(1024*1024);unsigned attempts=0;
    auto failure=[&]() -> TopologyBuild {if(++attempts==1)throw std::runtime_error("compile failed");return {first,128};};
    bool caught=false;try{recovering.get(request,failure);}catch(const std::runtime_error&){caught=true;}check(caught);
    check(recovering.get(request,failure)==first && recovering.get(request,failure)==first && attempts==2);
    std::cout<<"topology proxy: policy-separated keys, reference mode, eviction, concurrency and numeric isolation passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
