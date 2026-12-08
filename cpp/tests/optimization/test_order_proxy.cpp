#include "../../src/contraction/distribution/back/conditioned-order-cache/proxy.hpp"
#include "../../src/contraction/deferred/middle/contraction-order-search/strategy.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <atomic>
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool ok,std::source_location where=std::source_location::current()) {
    if(!ok)throw std::runtime_error("order proxy check at line "+std::to_string(where.line()));
}
int main(){try {
    const Integer axis=(Integer(1)<<130)+7;
    const ConditionalOrderKey key{{{axis},{axis}}, {}};
    const auto policy=Policy{}.with("0007",true);
    std::atomic<unsigned> calls=0;
    ConditionalOrderCompiler compiler=[&](const auto& request){++calls;return std::make_shared<const ContractionPlan>(ContractionPlan::compile(request.first,request.second));};
    const auto cached=conditional_order_query(policy,compiler);
    check(cached->semantic()==Semantic::distribution && cached->engine()==Engine::contraction);
    const auto first=cached->get(key);
    check(cached->get(key)==first && calls==1);
    std::vector<std::future<ConditionalOrderPlan>> parallel;
    for(unsigned i=0;i<12;++i)parallel.push_back(std::async(std::launch::async,[&]{return cached->get(key);}));
    for(auto& future:parallel)check(future.get()==first);
    check(calls==1);
    const auto direct=conditional_order_query(policy.with("0007",false),compiler);
    const auto a=direct->get(key),b=direct->get(key);
    check(a!=b && calls==3);
    // Every field of the exact key matters; no machine-word truncation of labels.
    cached->get({key.first,{axis}});
    cached->get({{{axis+1},{axis+1}}, {}});
    cached->get({{{axis,axis+1},{axis}}, {}});
    check(calls==6);
    cached->get({{{axis},{axis,axis+1}}, {}});
    check(calls==7);
    cached->get(key);check(calls==8); // Four-entry FIFO eviction.
    // Ownership survives eviction; coefficient changes must not reuse a number.
    std::vector<AdaptiveFactor> values{AdaptiveFactor(Factor{{axis},{{0,2},{1,3}}}),AdaptiveFactor(Factor{{axis},{{0,5},{1,7}}})};
    auto execute=[&](const auto& plan){Number value=1;for(const auto& factor:plan->execute(values,{}))value=value*factor.at(0);return value;};
    check(execute(first)==Number(31));
    values[1]=AdaptiveFactor(Factor{{axis},{{0,11},{1,13}}});
    check(execute(first)==Number(61) && execute(direct->get(key))==Number(61));
    // Candidate selection was moved intact, including backend-specific wide search.
    for(unsigned width:{3u,17u}) {
        ContractionPlan::Scopes shape(1);for(unsigned i=0;i<width;++i)shape[0].push_back(axis+i);
        std::atomic<unsigned> generated=0;
        auto generate=[&](unsigned){++generated;return ContractionPlan::preview(shape);};
        const auto baseline=BaselineOrder{}.execute({shape,generate});
        check(generated==1 && baseline.candidates==1);
        generated=0;const auto searched=CostedOrderSearch{}.execute({shape,generate});
        const unsigned expected=sizeof(Real)==sizeof(float) && width==17?19:3;
        check(generated==expected && searched.candidates==expected);
        check(searched.plan.width()==baseline.plan.width());
    }
    // Full order search has three candidates here; preview and explicit OFF
    // have one. Alternating identical shapes proves global policy isolation.
    const ContractionPlan::Scopes triangle{{axis,axis+1,axis+2}};
    for(unsigned repeat=0;repeat<3;++repeat)for(bool search:{true,false})for(bool shared:{true,false}) {
        const auto settings=Policy{}.with("0006",search).with("0047",shared);
        const auto plan=ContractionPlan::compile(triangle,{},settings);
        check(plan.candidates()==(search?3:1));
        check(ContractionPlan::preview(triangle,{},3,settings).candidates()==1);
        Factor raw;raw.variables=triangle.front();for(unsigned key=0;key<8;++key)raw.entries.emplace(Integer(key),Number(Integer(key+1)));
        const auto result=plan.execute({AdaptiveFactor(raw)},RepresentationPolicy{.optimizations=settings});
        check(result.size()==1 && result[0].at(0)==Number(36));
    }
    // Boundary limit bypasses the snapshot cache before allocating a huge plan.
    unsigned bounded_calls=0;
    auto bounded=conditional_order_query(policy,[&](const auto&){++bounded_calls;return first;});
    ConditionalOrderKey large;large.first.emplace_back(16385,axis);
    bounded->get(large);bounded->get(large);check(bounded_calls==2);
    large.first.front().pop_back();bounded->get(large);bounded->get(large);check(bounded_calls==3);
    // Failed computation must not publish an entry; later requests can recover.
    unsigned attempts=0;
    auto failing=conditional_order_query(policy,[&](const auto&){if(++attempts==1)throw std::runtime_error("producer failure");return first;});
    bool rejected=false;try{failing->get(key);}catch(const std::runtime_error&){rejected=true;}check(rejected);
    check(failing->get(key)==first && failing->get(key)==first && attempts==2);
    // The actual FactorContraction and copied conditional frontiers use the proxy.
    for(bool enabled:{false,true}) {
        auto settings=Policy{}.with("0007",enabled);
        const auto graph=FactorGraph::from_factors({{{axis},{{0,2},{1,3}}},{{axis},{{0,5},{1,7}}}},{axis});
        const auto frontier=FactorContraction::prepare_queries(graph,2,false,settings);
        check(frontier.contracted().result()==Number(31));
        check(frontier.contracted().result()==Number(31));
        for(unsigned bit=0;bit<2;++bit) {
            auto query=frontier.with_observations(FactorGraph::from_factors({{{axis},{{Integer(bit),1}}}}));
            check(query.contracted().result()==Number(bit?21:10));
        }
        const auto branches=frontier.split(axis);check(branches[0]==Number(10) && branches[1]==Number(21));
    }
    std::cout<<"conditional order proxy: ON/OFF calls, exact keys, eviction, recovery, concurrent use and numeric isolation passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
