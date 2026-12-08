#include "../../src/representation/deferred/middle/representation-storage-tiebreak/strategy.hpp"
#include "../../src/representation/deferred/middle/conversion-outcome-cache/proxy.hpp"
#include "../../src/representation/deferred/middle/representation-choice/strategy.hpp"
#include "carrier/representation/deferred/middle/factor_network.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/factor_network_session.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <atomic>
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool value,std::source_location line=std::source_location::current()) {if(!value)throw std::runtime_error("conversion module check at line "+std::to_string(line.line()));}
int main(){try {
    {
        const TensorTrain initial({TensorTrain::DenseCore{1,1,{1,Number(Complex{0,1})}},TensorTrain::GatherCore{1,1,{0,0},{1,0}}});
        auto session=Carrier::quantum(initial).session();
        session.gate(Gate::cx(0,1));session.gate(Gate::z(1));session.compile();
        const auto snapshot=session.snapshot();
        for(bool compressed:{true,false,true}) {
            const auto policy=Policy{}.with("0017",compressed);
            const auto selected=snapshot.with_optimizations(policy);
            const auto distribution=selected.distribution();
            for(unsigned key=0;key<4;++key) {
                const Number expected=key==0?Number(1):key==3?Number(Complex{0,-1}):Number(0);
                check(selected.amplitude(key)==expected);
                check(selected.factor_network(key).session().compile().amplitude()==expected);
                check(distribution.marginal(3,key)==Real(key==0 || key==3?0.5:0));
            }
        }
    }
    for(bool direct:{true,false,true}) {
        const auto selected=Policy{}.with("0024",direct);
        auto session=Carrier::quantum(2).with_optimizations(selected).session();
        session.gate(Gate::h(0));session.gate(Gate::cx(0,1));session.compile();
        const auto quantum=session.snapshot();
        for(unsigned key=0;key<4;++key) {
            const auto slices=quantum.factor_network(key);check(slices.optimizations()==selected);
            const auto actual=slices.session().compile().amplitude();
            const auto expected=(key==0 || key==3)?Gate::h(0).matrix()[0]:Number(0);
            const auto delta=(actual-expected).complex();using std::abs;
            check(abs(delta.real)+abs(delta.imag)<Real(4096)*std::numeric_limits<Real>::epsilon());
        }

        const Factor raw{{2,0,1},{{0,2},{1,3},{5,7}}};
        const auto dd=DecisionDiagram::from_sparse(raw,100000,selected);
        const auto rebound=dd.with_optimizations(selected.with("0024",!direct)).sparse(100000,selected);
        check(rebound.variables==std::vector<Integer>({0,1,2}));
        check(rebound.entries==std::map<Integer,Number>({{0,2},{4,3},{6,7}}));
        const auto walsh=dd.walsh(100000);
        const auto sparse=walsh.sparse(100000,selected);
        RepresentationPolicy settings;settings.optimizations=selected;settings.minimum_entries=0;
        const auto converted=AdaptiveFactor(walsh).optimized(settings);
        const AdaptiveFactor restored(sparse,selected);
        for(unsigned key=0;key<8;++key) {
            const Number expected=key==0?2:key==4?3:key==6?7:0;
            check(walsh.at(key)==expected);check(restored.at(key)==expected);check(converted.at(key)==expected);
        }
    }

    auto source=std::make_shared<const int>(5);
    RepresentationPolicy policy;policy.optimizations=Policy{}.with("0049",true);
    std::atomic<unsigned> calls=0;
    auto compute=[&]{++calls;return std::pair{std::make_shared<const int>(7),std::size_t(1)};};
    auto cached=conversion_result<int>({source,policy,compute});
    check(conversion_result<int>({source,policy,compute})==cached && calls==1);
    auto off=policy;off.optimizations=off.optimizations.with("0049",false);
    check(*conversion_result<int>({source,off,compute})==7);
    check(*conversion_result<int>({source,off,compute})==7 && calls==3);
    auto other=policy;other.optimizations=other.optimizations.with("0140",false);
    conversion_result<int>({source,other,compute});check(calls==4);
    other.minimum_entries=5;conversion_result<int>({source,other,compute});check(calls==5);
    other.walsh=false;conversion_result<int>({source,other,compute});check(calls==6);
    other.dd=false;conversion_result<int>({source,other,compute});check(calls==7);
    other.trial_work=2;conversion_result<int>({source,other,compute});check(calls==8);
    auto oversized=[&]{++calls;return std::pair{std::make_shared<const int>(7),std::size_t(3)};};
    auto big=std::make_shared<const int>(8);conversion_result<int>({big,other,oversized});conversion_result<int>({big,other,oversized});check(calls==10);
    CachedConversion<int> owned;
    std::vector<std::shared_ptr<const int>> owners;
    for(unsigned i=0;i<33;++i){owners.push_back(std::make_shared<const int>(int(i)));owned.execute({owners.back(),policy,compute});}
    auto before=calls.load();owned.execute({owners.front(),policy,compute});check(calls==before+1);
    CachedConversion<int> expiring;
    auto temporary=std::make_shared<const int>(11);
    std::weak_ptr<const int> result=expiring.execute({temporary,policy,compute});temporary.reset();
    expiring.execute({source,policy,compute});check(result.expired());
    CachedConversion<int> recovering;unsigned attempts=0;
    auto failure=[&]() -> std::pair<std::shared_ptr<const int>,std::size_t>{if(++attempts==1)throw std::runtime_error("conversion failure");return {source,1};};
    bool caught=false;try{recovering.execute({source,policy,failure});}catch(const std::runtime_error&){caught=true;}check(caught);
    recovering.execute({source,policy,failure});recovering.execute({source,policy,failure});check(attempts==2);
    std::atomic<unsigned> thread_calls=0;
    auto run=[&]{auto fn=[&]{++thread_calls;return std::pair{std::make_shared<const int>(1),std::size_t(1)};};conversion_result<int>({source,policy,fn});conversion_result<int>({source,policy,fn});};
    auto left=std::async(std::launch::async,run),right=std::async(std::launch::async,run);left.get();right.get();check(thread_calls==2);
    const auto storage_on=Policy{}.with("0048",true),storage_off=Policy{}.with("0048",false);
    check(prefer_representation({{4,TensorBackend::dd},{4,TensorBackend::sparse}},storage_on));
    check(!prefer_representation({{4,TensorBackend::dd},{4,TensorBackend::sparse}},storage_off));
    check(!prefer_representation({{4,TensorBackend::sparse},{4,TensorBackend::dd}},storage_on));
    check(prefer_representation({{3,TensorBackend::sparse},{4,TensorBackend::sparse}},storage_off));
    check(!prefer_representation({{5,TensorBackend::dd},{4,TensorBackend::sparse}},storage_on));
    // Find an actual equal-unit sparse/DD pair, rather than assuming node layout.
    bool exercised=false;
    for(unsigned mask=1;mask<256 && !exercised;++mask) {
        Factor raw;raw.variables={0,1,2};for(unsigned key=0;key<8;++key)if(mask&(1u<<key))raw.entries.emplace(Integer(key),1);
        if(raw.entries.size()<4)continue;
        auto dd=DecisionDiagram::from_sparse(raw);
        if(dd.nodes()!=raw.entries.size())continue;
        RepresentationPolicy settings;settings.walsh=false;settings.optimizations=storage_on;
        AdaptiveFactor sparse(raw);const auto optimized=sparse.optimized(settings);
        settings.optimizations=storage_off;const auto reference=sparse.optimized(settings);
        const auto expected=AdaptiveFactor(dd).storage_bytes()<sparse.storage_bytes()?TensorBackend::dd:TensorBackend::sparse;
        check(optimized.backend()==expected && reference.backend()==TensorBackend::sparse);
        check(optimized.storage_bytes()<=sparse.storage_bytes());
        for(unsigned key=0;key<8;++key)check(optimized.at(key)==sparse.at(key) && reference.at(key)==sparse.at(key));
        exercised=true;
    }
    check(exercised);
    Factor constant;constant.variables={0,1,2,3};for(unsigned key=0;key<16;++key)constant.entries.emplace(Integer(key),1);
    const AdaptiveFactor input(constant);
    for(bool choose:{true,false})for(bool cache:{true,false}) {
        RepresentationPolicy settings;settings.optimizations=Policy{}.with("0140",choose).with("0049",cache);
        const auto result=input.optimized(settings);
        check(choose?result.units()<input.units():result.backend()==TensorBackend::sparse && result.units()==16);
        for(unsigned key=0;key<16;++key)check(result.at(Integer(key))==Number(1));
        check(input.optimized(settings).backend()==result.backend());
        // Scaled boundary materialization is another entry to representation choice.
        FactorNetworkResult boundary;boundary.factors={input};boundary.exponent=1;boundary.optimizations=settings.optimizations;
        const auto materialized=boundary.materialized();check(materialized.size()==1);
        for(unsigned key=0;key<16;++key)check(materialized[0].at(Integer(key))==Number(2));
        if(!choose)check(materialized[0].backend()==TensorBackend::sparse);
    }
    std::cout<<"conversion modules: policy isolation, bounded thread-local cache, reference representation and scaled boundaries passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
