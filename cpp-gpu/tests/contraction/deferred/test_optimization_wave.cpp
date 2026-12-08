#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <iostream>
#include "carrier/common/execution/compute_backend.hpp"
#include <stdexcept>
using namespace carrier;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main(int argc,char** argv){try {
    if(argc>1) {
        ComputeExecutor::select(parse_compute_backend(argv[1]));
        std::vector<TensorTrain::Core> cores;
        for(unsigned pair=0;pair<35;++pair) {
            cores.emplace_back(TensorTrain::GatherCore{1,2,{0,1},{Number(0.70710677f),Number(0.70710677f)}});
            cores.emplace_back(TensorTrain::GatherCore{2,1,{0,0,0,0},{1,0,0,1}});
        }
        auto state=Carrier::quantum(TensorTrain(std::move(cores))).session().compile();
        const auto before=ComputeExecutor::statistics();
        auto first=state.sample(1024,Integer(42));auto second=state.sample(1024,Integer(42));
        require(first.counts==second.counts,"indexed histogram reproducibility failed");
        require(!first.counts.empty(),"histogram lost outcomes");
        Integer total=0;for(const auto& [key,count]:first.counts){for(unsigned bit=0;bit<70;bit+=2)require(((key>>bit)&1)==((key>>(bit+1))&1),"histogram invalid Bell pair");total+=count;}
        require(total==1024,"histogram lost shots");
        require(ComputeExecutor::statistics().dispatches>before.dispatches,"histogram did not execute on GPU");
        ComputeExecutor::select(ComputeBackend::cpu);
        auto cpu=state.sample(1024,Integer(42));
        require(first.counts==cpu.counts,"histogram changed per-shot RNG streams");
        std::cout<<"GPU histogram tests passed\n";return 0;
    }

    const Integer axis=(Integer(1)<<130)+7;
    std::vector<AdaptiveFactor> inputs{AdaptiveFactor(Factor{{axis},{{0,2},{1,3}}}),AdaptiveFactor(Factor{{axis},{{0,5},{1,7}}})};
    const auto scopes=ContractionPlan::Scopes{{axis},{axis}};
    auto evaluate=[&](const std::vector<AdaptiveFactor>& values){auto p=ContractionPlan::compile(scopes);auto out=p.execute(values,RepresentationPolicy{false,false,0,4});Number value=1;for(const auto& f:out)value=value*f.at(0);return value;};
    require(evaluate(inputs)==Number(31),"wide labels changed by plan interning");
    inputs[1]=AdaptiveFactor(Factor{{axis},{{0,11},{1,13}}});
    require(evaluate(inputs)==Number(61),"topology cache reused stale numeric values");
    Parallel::for_each(12,1,[&](std::size_t){require(evaluate(inputs)==Number(61),"concurrent cached plan mismatch");});
    auto shared_plan=ContractionPlan::compile(scopes);
    Parallel::for_each(96,1,[&](std::size_t i) {
        auto values=inputs;
        values[1]=AdaptiveFactor(Factor{{axis},{{0,Integer(i+1)},{1,7}}});
        auto result=shared_plan.execute(values,RepresentationPolicy{false,false,0,4});
        require(result.at(0).at(0)==Number(Integer(2*(i+1)+21)),"shared numeric memo reused another query");
        auto again=shared_plan.execute(values,RepresentationPolicy{false,false,0,4});
        require(again.at(0).at(0)==result.at(0).at(0),"shared numeric memo repeat mismatch");
    });
    // Exercise indexed cache eviction and all request-key fields concurrently.
    Parallel::for_each(600,1,[&](std::size_t i) {
        const Integer label=axis+Integer(i%300);
        const ContractionPlan::Scopes shape{{label},{label}};
        const auto plan=ContractionPlan::preview(shape,{label},i%4);
        require(plan.output_scopes()==shape,"retained preview cache mismatch");
        require(ContractionPlan::compile(shape).output_scopes().size()==1,"compiled cache mismatch");
    });
    require(evaluate(inputs)==Number(61),"cache eviction corrupted numeric memo");
    auto dd=DecisionDiagram::from_sparse(Factor{{5,axis},{{0,1},{1,2},{2,3},{3,4}}});
    Parallel::for_each(24,1,[&](std::size_t i) {
        require(dd.at(Integer(i%4))==Number(Integer(i%4+1)),"DD cached levels changed lookup");
        require(dd.contract(0,0)==Number(10),"concurrent DD level/mass preparation failed");
    });
    require(dd.walsh(4096).at(3)==Number(4),"DD cached levels changed Walsh transform");
    auto session=Carrier::quantum(3).session();session.gate("h",{0}).end_layer().gate("cx",{0,1}).end_layer().end_layer().gate("cx",{1,2});
    auto state=session.compile();
    require(abs(state.amplitude(0).complex().real-state.amplitude(7).complex().real)<Number::decimal("0.00001").real(),"layer batching changed state");
    require(state.amplitude(1).is_zero(),"layer batching introduced amplitude");
    auto a=state.sampling().sampler(state.distribution(),Integer(123));
    auto b=state.sampling().sampler(state.distribution(),Integer(123));
    Integer callbacks=0;auto quiet=a.sample(512),streamed=b.sample(512,[&](const Integer&,const Integer&){++callbacks;});
    require(callbacks==512 && quiet.counts==streamed.counts,"throughput changed seeded counts");
    std::cout<<"optimization wave tests passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
