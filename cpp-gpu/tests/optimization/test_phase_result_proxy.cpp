#include "../../src/contraction/individual/back/phase-result-cache/proxy.hpp"
#include "../../src/contraction/deferred/middle/phase-hoist/command.hpp"
#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>
using namespace carrier;
using namespace carrier::optimization;
void require(bool value) {if(!value) throw std::runtime_error("phase result proxy assertion failed");}
int main() {
    try {
        const Integer high=Integer(1)<<90;
        const std::map<Integer,Complex> terms{{0,{1,0}},{3,{2,0}},{high|3,{Real(0.25),Real(0.5)}},{high|1,{Real(-0.5),0}}};
        const std::map<Integer,std::size_t> positions{{0,0},{1,1},{3,2}};
        const auto folded=prepare_phase_terms({terms,positions,3},Policy{}.with("0128",true));
        const auto unfolded=prepare_phase_terms({terms,positions,3},Policy{}.with("0128",false));
        require(folded.varying.size()==2 && unfolded.varying.size()==4);
        for(const Integer upper:std::vector<Integer>{0,1,high>>3}) {
            std::vector<std::pair<std::uint32_t,Complex>> a{{0,{}},{1,{}},{3,{}}},b=a;
            folded.apply(upper,a);unfolded.apply(upper,b);require(a==b);
        }
        std::atomic<unsigned> calls=0,keys_computed=0;
        const PhaseProducer source=[&](const std::vector<Integer>& keys){
            ++calls;keys_computed+=keys.size();std::vector<Number> out;
            for(const auto& key:keys)out.emplace_back(Integer(key+7));return out;
        };
        CachedPhaseResults cached;DirectPhaseResults direct;
        const Integer wide=Integer(1)<<100;
        const std::vector<Integer> keys{wide,3,wide,2};
        auto first=cached.evaluate(keys,source);require(calls==1 && keys_computed==3);
        require(cached.evaluate(keys,source)==first && calls==1);
        auto overlap=cached.evaluate({3,5,5},source);require(calls==2 && keys_computed==4);
        require(overlap[0]==Number(10) && overlap[1]==Number(12) && overlap[2]==Number(12));
        require(direct.evaluate(keys,source)==first);require(direct.evaluate(keys,source)==first);require(calls==4);
        require(direct.evaluate({},source).empty() && cached.evaluate({},source).empty() && calls==4);
        CachedPhaseResults concurrent;
        auto a=std::async(std::launch::async,[&]{return concurrent.evaluate(keys,source);});
        auto b=std::async(std::launch::async,[&]{return concurrent.evaluate(keys,source);});
        require(a.get()==first && b.get()==first && calls==5);
        std::vector<Integer> large;for(unsigned k=0;k<4100;++k)large.emplace_back(k);
        CachedPhaseResults bounded;const auto all=bounded.evaluate(large,source);
        require(all.size()==large.size());for(unsigned k=0;k<all.size();++k)require(all[k]==Number(k+7));
        const auto before=calls.load();bounded.evaluate({0},source);require(calls==before+1);
        const auto after=calls.load();bounded.evaluate({4099},source);require(calls==after);
        CachedPhaseResults errors;bool failed=false;
        try {errors.evaluate({1},[](const auto&)->std::vector<Number>{throw std::runtime_error("producer");});}
        catch(const std::runtime_error&){failed=true;}require(failed);
        failed=false;try {errors.evaluate({1},[](const auto&){return std::vector<Number>{};});}
        catch(const std::invalid_argument&){failed=true;}require(failed);
        require(errors.evaluate({1},source)[0]==Number(8));
        std::cout<<"phase proxy: on/off calls, overlap, wide keys, concurrency, eviction, exceptions passed\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
