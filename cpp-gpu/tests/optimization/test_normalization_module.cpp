#include "../../src/representation/deferred/middle/normalization-cache/proxy.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <atomic>
#include <future>
#include <iostream>
#include <limits>
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool value,std::source_location where=std::source_location::current()){if(!value)throw std::runtime_error("normalization module check at line "+std::to_string(where.line()));}
int main(){try {
    auto source=std::make_shared<const int>(9);const auto on=Policy{}.with("0164",true),off=on.with("0164",false);
    unsigned calls=0;auto compute=[&]{++calls;return std::pair{std::make_shared<const int>(3),std::size_t(2)};};
    auto first=normalization_result<int>({source,2,on,compute});
    check(normalization_result<int>({source,2,on,compute})==first && calls==1);
    normalization_result<int>({source,2,off,compute});normalization_result<int>({source,2,off,compute});check(calls==3);
    normalization_result<int>({source,2,on.with("0140",false),compute});check(calls==4);
    CachedNormalization<int> bounded;
    bounded.execute({source,std::numeric_limits<std::size_t>::max(),on,compute});bounded.execute({source,4095,on,compute});check(calls==6);
    auto before=calls;bounded.execute({source,2,on,compute});bounded.execute({source,2,on,compute});check(calls==before+1);
    std::vector<std::shared_ptr<const int>> owners;
    for(unsigned i=0;i<65;++i){owners.push_back(std::make_shared<const int>(int(i)));bounded.execute({owners.back(),2,on,compute});}
    before=calls;bounded.execute({source,2,on,compute});check(calls==before+1);
    CachedNormalization<int> budget;
    for(unsigned i=0;i<5;++i)budget.execute({owners[i],4094,on,compute});
    before=calls;budget.execute({owners[0],4094,on,compute});check(calls==before+1);
    CachedNormalization<int> recovering;unsigned attempts=0;
    auto fail=[&]() -> std::pair<std::shared_ptr<const int>,std::size_t>{if(++attempts==1)throw std::runtime_error("normalization failed");return {source,2};};
    bool rejected=false;try{recovering.execute({source,2,on,fail});}catch(const std::runtime_error&){rejected=true;}check(rejected);
    recovering.execute({source,2,on,fail});recovering.execute({source,2,on,fail});check(attempts==2);
    std::atomic<unsigned> thread_calls=0;auto run=[&]{auto fn=[&]{++thread_calls;return std::pair{source,std::size_t(2)};};normalization_result<int>({source,2,on,fn});normalization_result<int>({source,2,on,fn});};
    auto left=std::async(std::launch::async,run),right=std::async(std::launch::async,run);left.get();right.get();check(thread_calls==2);
    const Factor raw{{0,1},{{0,2},{1,4},{2,6},{3,8}}};
    const std::vector<AdaptiveFactor> factors{AdaptiveFactor(raw),AdaptiveFactor(DecisionDiagram::from_sparse(raw)),AdaptiveFactor(WalshSpectrum(raw.variables,raw.entries))};
    for(bool direct:{true,false,true})for(const auto& factor:factors)for(const auto& base:{on,off}) {
        const auto policy=base.with("0024",direct);
        const auto normalized=factor.rescaled(policy);const auto repeated=factor.rescaled(policy);
        for(unsigned key=0;key<4;++key){check(normalized.at(key)==factor.at(key)*Number(Real(0.0625)));check(repeated.at(key)==normalized.at(key));}
    }
    for(const auto& policy:{on,off})check(AdaptiveFactor(Factor{{0},{}}).rescaled(policy).zero());
    std::cout<<"normalization cache: reference path, bounded ownership, overflow-safe budgets, thread isolation and exact binary scale passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
