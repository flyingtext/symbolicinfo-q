#include "carrier/common/execution/compute_backend.hpp"
#include "../../test_support.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <future>
namespace {
using namespace carrier;
Number total(const std::vector<AdaptiveFactor>& factors) {
    Number result=1;for(const auto& factor:factors) result=result*factor.at(0);return result;
}
}
void test_query_optimizations() {
    using namespace carrier;
    const std::vector<AdaptiveFactor> factors{
        AdaptiveFactor(Factor{{1,100},{{0,1},{1,2},{2,3},{3,4}}}),
        AdaptiveFactor(Factor{{1,200},{{0,2},{2,1},{3,5}}}),
        AdaptiveFactor(Factor{{300,400},{{0,1},{1,3},{2,2},{3,7}}})};
    ConditionalPlanCache queries(factors,{100,200,300,400});
    auto oracle=[&](const Integer& mask,const Integer& pattern) {
        Number sum;
        // Independent enumeration of the five original Boolean axes.
        for(Integer assignment=0;assignment<32;++assignment) if(((assignment>>1)&mask)==pattern) {
            const auto a=factors[0].at(assignment&3);
            const auto b=factors[1].at((assignment&1)|((assignment>>1)&2));
            const auto c=factors[2].at(assignment>>3);
            sum=sum+a*b*c;
        }
        return sum;
    };
    for(Integer mask=0;mask<16;++mask) for(Integer pattern=0;pattern<16;++pattern) if((pattern&mask)==pattern) {
        CHECK(queries.mass(mask,pattern)==oracle(mask,pattern));
        for(std::size_t bit=0;bit<4;++bit) {
            auto pair=queries.split(mask,pattern,bit);const Integer flag=Integer(1)<<bit;
            for(std::size_t value=0;value<2;++value) {
                const Integer desired=value?flag:Integer(0);
                const auto expected=(mask&flag)!=0 && (pattern&flag)!=desired?Number(0):oracle(mask|flag,(pattern&~flag)|desired);
                CHECK(pair[value]==expected);
            }
        }
    }
    CHECK(queries.mass(16,16).is_zero());
    CHECK(queries.mass(0,1).is_zero());
    throws<std::out_of_range>([&]{queries.split(0,0,4);});
    auto first=std::async(std::launch::async,[&]{return queries.mass(3,1);});
    CHECK(queries.mass(3,2)==oracle(3,2));CHECK(first.get()==oracle(3,1));
    CHECK(queries.stats().hits>0);CHECK(queries.stats().shared_boundaries>0);
    // Snapshot identity: equivalent topology with different weights never shares values.
    auto changed=factors;changed[2]=AdaptiveFactor(Factor{{300,400},{{0,19}}});
    ConditionalPlanCache other(changed,{100,200,300,400});
    CHECK(other.mass(0,0)!=queries.mass(0,0));

    const std::vector<AdaptiveFactor> independent{factors[0],factors[2]};
    auto decision=DecisionMassPlan::compile(independent,{1,100,300,400});
    CHECK(decision.has_value());CHECK(decision->nodes()>0);
    for(Integer mask=0;mask<16;++mask) for(Integer pattern=0;pattern<16;++pattern) if((pattern&mask)==pattern) {
        Number expected;
        for(Integer key=0;key<16;++key) if((key&mask)==pattern)
            expected=expected+independent[0].at(key&3)*independent[1].at(key>>2);
        CHECK(decision->mass(mask,pattern)==expected);
    }
    CHECK(!DecisionMassPlan::compile(factors,{100,200,300,400}));
    CHECK(!DecisionMassPlan::compile(independent,{1,100,300,400},1));
    const auto lazy_dd=DecisionDiagram::from_walsh(WalshSpectrum({1,2,3,4},{{0,2},{8,1}}));
    auto lazy=std::async(std::launch::async,[&]{return lazy_dd.contract(8,8);});
    CHECK(lazy_dd.contract(1,1)==32/2);CHECK(lazy.get()==8);

    // Dense clique forces exact slicing. Gray workspaces are private and every
    // assignment contributes, even with a memo too small for an outer table.
    std::vector<AdaptiveFactor> clique;ContractionPlan::Scopes scopes;
    for(Integer a=0;a<5;++a) for(Integer b=a+1;b<5;++b) {
        Factor f{{a,b},{{0,1},{1,2},{2,3},{3,5}}};
        scopes.push_back(f.variables);clique.emplace_back(f);
    }
    const RepresentationPolicy policy{false,false,0,4};
    const auto plan=ContractionPlan::compile(scopes);
    const auto baseline=ContractionPlan::preview(scopes);
    CHECK(plan.candidates()>1);CHECK(plan.work()<=baseline.work());CHECK(plan.width()<=baseline.width());
    const auto expected=total(plan.execute(clique,policy));
    CHECK(!ContractionPlan::floating_sum(clique)); // Exact integer route is preserved.
    std::vector<AdaptiveFactor> floating_clique;
    for(const auto& scope:scopes) floating_clique.emplace_back(Factor{scope,{{0,Real(1)},{1,Real(2)},{2,Real(3)},{3,Real(5)}}});
    floating_clique[0]=AdaptiveFactor(Factor{{0,1},{{0,Complex{0.5f,0.25f}},{1,Real(0.75f)},{2,Real(-0.25f)},{3,Real(0.5f)}}});
    const auto float_expected=total(plan.execute(floating_clique,policy)).complex();
    ContractionPlan::FloatStats float_stats;
    const auto float_result=ContractionPlan::floating_sum(floating_clique,2,1U<<20,&float_stats);
    CHECK(float_result.has_value());
    CHECK(std::abs(float_result->complex().real-float_expected.real)<0.02f);
    CHECK(std::abs(float_result->complex().imag-float_expected.imag)<0.02f);
    CHECK(float_stats.assignments>1);CHECK(float_stats.width<=2);
    if(is_gpu_backend(ComputeExecutor::selected())) CHECK(float_stats.workers==0);
    else CHECK(float_stats.workers==std::min(Integer(Parallel::concurrency()),float_stats.assignments));
    CHECK(float_stats.workspace_bytes<=(1U<<20));
    auto concurrent_float=std::async(std::launch::async,[&]{return ContractionPlan::floating_sum(floating_clique,2,1U<<20);});
    CHECK(concurrent_float.get()==float_result);
        ContractionPlan::ConditioningStats serial,parallel,outer;
    auto serial_result=ContractionPlan::sliced(clique,policy,{},1,128,Integer(1)<<30,&serial);
    CHECK(serial_result.has_value());CHECK(total(*serial_result)==expected);
    CHECK(serial.workers<=Integer(Parallel::concurrency()));CHECK(serial.assignments>1);
    CHECK(serial.gray_transitions==serial.assignments-serial.workers);
    auto parallel_result=ContractionPlan::sliced(clique,policy,{},1,16,Integer(1)<<30,&parallel);
    CHECK(parallel_result.has_value());CHECK(total(*parallel_result)==expected);
    CHECK(parallel.assignments==serial.assignments);
    CHECK(parallel.workers==std::min(Integer(Parallel::concurrency()),parallel.assignments));
    CHECK(parallel.gray_transitions==parallel.assignments-parallel.workers);
    auto outer_result=ContractionPlan::sliced(clique,policy,{},1,32768,0,&outer);
    CHECK(outer_result.has_value());CHECK(total(*outer_result)==expected);
    CHECK(outer.workers==1);CHECK(outer.reused_nodes>0);
}
