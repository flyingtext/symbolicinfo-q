#include "../../test_support.hpp"
#include "carrier/common/numeric/float_lanes.hpp"
#include <bit>
#include "carrier/contraction/deferred/back/float_contraction_kernel.hpp"
#include "carrier/contraction/deferred/back/float_conditioning_memo.hpp"
#include <future>
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/contraction/distribution/back/conditional_mass_batch.hpp"
#include "carrier/common/numeric/exact_complex.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace {
using namespace carrier;
void near(const Number& a,const Number& b) {
    const auto delta=(a-b).complex();const auto z=b.complex();
    CHECK(abs(delta.real)+abs(delta.imag)<Real(2e-5f)*(1+abs(z.real)+abs(z.imag)));
}
Number naive(const std::vector<AdaptiveFactor>& factors) {
    Number result=0;
    for(std::size_t key=0;key<16;++key) {
        Number value=1;
        for(const auto& factor:factors) {
            Integer local=0;
            for(std::size_t i=0;i<factor.variables().size();++i)
                if((key>>detail::index(factor.variables()[i]))&1) boost::multiprecision::bit_set(local,i);
            value=value*factor.at(local);
        }
        result=result+value;
    }
    return result;
}
}
void test_backend_transfer() {
    using namespace carrier;
    for(Real ar:{0.0f,-0.0f,1.0f,-1.0f,0.3f}) for(Real ai:{0.0f,-0.0f,1.0f,-1.0f,0.7f})
    for(Real br:{0.0f,-0.0f,1.0f,-1.0f,0.2f}) for(Real bi:{0.0f,-0.0f,1.0f,-1.0f}) {
        Complex a{ar,ai},b{br,bi};Complex expected;
        if((ar==0 && ai==0)||(br==0 && bi==0)) expected={0,0};
        else if(ar==1 && ai==0) expected=b;
        else if(br==1 && bi==0) expected=a;
        else expected={ar*br-ai*bi,ar*bi+ai*br};
        const auto actual=(Number(a)*Number(b)).complex();
        CHECK(std::bit_cast<std::uint32_t>(actual.real)==std::bit_cast<std::uint32_t>(expected.real));
        CHECK(std::bit_cast<std::uint32_t>(actual.imag)==std::bit_cast<std::uint32_t>(expected.imag));
    }
    auto packed=[]<std::size_t Width>() {
        using Lanes=FloatBatchLanes<Width>;
        Lanes a,b;
        const Real values[]{0.0f,-0.0f,1.0f,-1.0f,0.3f,0.7f,1e-38f,1e20f};
        for(unsigned trial=0;trial<64;++trial) {
            for(std::size_t i=0;i<Width;++i) {
                a.real[i]=values[(trial+i)%8];a.imag[i]=values[(trial/8+i)%7];
                b.real[i]=values[(trial/4+i)%7];b.imag[i]=values[(trial/2+i)%7];
            }
            const auto out=Lanes::multiply(a,b);
            for(std::size_t i=0;i<Width;++i) {
                const auto expected=(Number(Complex{a.real[i],a.imag[i]})*Number(Complex{b.real[i],b.imag[i]})).complex();
#ifndef CARRIER_FMA
                CHECK(std::bit_cast<std::uint32_t>(out.real[i])==std::bit_cast<std::uint32_t>(expected.real));
                CHECK(std::bit_cast<std::uint32_t>(out.imag[i])==std::bit_cast<std::uint32_t>(expected.imag));
#else
                near(Number(Complex{out.real[i],out.imag[i]}),Number(expected));
#endif
            }
        }
        a.real.fill(std::numeric_limits<Real>::max());a.imag.fill(0);b.real.fill(2);b.imag.fill(0);
        throws<std::overflow_error>([&]{Lanes::multiply(a,b);});
        a.real.fill(0);const auto zeros=Lanes::multiply(a,b);
        for(auto x:zeros.real) CHECK(x==0);
    };
    packed.template operator()<4>();packed.template operator()<8>();packed.template operator()<16>();
    // Exercise packed kernels above their 128-output threshold.
    for(unsigned axis=0;axis<8;++axis) {
        DenseKernel::Scopes shape(3,std::vector<Integer>{0,1,2,3,4,5,6,7});
        auto kernel=DenseKernel::compile(shape,Integer(axis));CHECK(kernel);
        std::vector<std::vector<Number>> values(3,std::vector<Number>(256));
        std::vector<std::span<const Number>> inputs;
        for(std::size_t i=0;i<3;++i) {
            for(std::size_t k=0;k<256;++k) values[i][k]=Complex{Real(int(k%11)-5)/8,Real(int((k+i)%7)-3)/16};
            inputs.emplace_back(values[i]);
        }
        std::vector<Number> output(128);kernel->execute(inputs,output);
        for(std::size_t k=0;k<128;++k) near(output[k],kernel->cell(inputs,k));
    }
    const Number huge_complex(Complex{Real(1e30f),Real(1e30f)});
    near(huge_complex/huge_complex,Number(1));
    const Number tiny_complex(Complex{Real(1e-30f),Real(1e-30f)});
    near(tiny_complex/tiny_complex,Number(1));
    for(std::size_t arity=1;arity<=5;++arity) for(std::size_t axis=0;axis<4;++axis) {
        DenseKernel::Scopes scopes(arity,std::vector<Integer>{0,1,2,3});
        const auto kernel=DenseKernel::compile(scopes,Integer(axis));CHECK(kernel);
        CHECK(kernel==DenseKernel::compile(scopes,Integer(axis)));
        std::vector<std::vector<Number>> values(arity,std::vector<Number>(16));
        std::vector<std::span<const Number>> inputs;
        for(std::size_t i=0;i<arity;++i) {
            for(std::size_t k=0;k<16;++k) values[i][k]=Complex{Real(k+i+1)/7,Real(k%3)/11};
            inputs.emplace_back(values[i]);
        }
        std::vector<Number> out(8);kernel->execute(inputs,out);
        for(std::size_t k=0;k<8;++k) {
            const auto mask=(std::size_t(1)<<axis)-1,low=(k&mask)|((k&~mask)<<1),high=low+(std::size_t(1)<<axis);
            Number a=1,b=1;for(const auto& input:inputs) {a=a*input[low];b=b*input[high];}
            near(out[k],a+b);
        }
        throws<std::invalid_argument>([&]{kernel->execute(inputs,std::span<Number>(out.data(),7));});
    }
    std::vector<AdaptiveFactor> factors;
    DenseKernel::Scopes scopes{{0,1},{0,2},{2,3}};
    for(std::size_t i=0;i<scopes.size();++i) {
        Factor f{scopes[i],{}};
        for(std::size_t k=0;k<4;++k) f.entries.emplace(Integer(k),Integer((Integer(1)<<200)+k+i));
        factors.emplace_back(f);
    }
    std::vector<DenseProgram::Step> steps{{0,{0,1},0},{1,{3},1},{2,{4,2},2},{3,{5},3}};
    const auto program=DenseProgram::compile(scopes,steps,{6});CHECK(program);
    CHECK(program->fused_steps()==2);CHECK(program->arena_cells()==3);
    CHECK(!DenseProgram::compile(scopes,steps,{6},2));
    const auto expected=naive(factors);
    for(unsigned repeat=0;repeat<3;++repeat) {
        const auto result=program->execute(factors,{false,false,0,0});CHECK(result && result->size()==1);
        CHECK((*result)[0].at(0)==expected);
    }
    Parallel::for_each(16,1,[&](std::size_t i) {
        auto changed=factors;Factor f{{0,1},{{0,Integer(i+1)},{1,2},{2,3},{3,4}}};changed[0]=AdaptiveFactor(f);
        auto result=program->execute(changed,{false,false,0,0});CHECK(result);
        CHECK((*result)[0].at(0)==naive(changed));
    });
    for(std::size_t n:{2,4,8,16}) {
        std::vector<Number> a(n*n),b(n*n);
        for(std::size_t k=0;k<n*n;++k) {a[k]=Integer(k%7)-3;b[k]=Integer(k%11)-5;}
        const auto product=local_matrix_product(a,b,n);
        for(std::size_t r=0;r<n;++r) for(std::size_t c=0;c<n;++c) {
            Number sum=0;for(std::size_t k=0;k<n;++k) sum=sum+a[r*n+k]*b[k*n+c];CHECK(product[r*n+c]==sum);
        }
    }
    const auto saved_backend=ComputeExecutor::selected();ComputeExecutor::select(ComputeBackend::cpu);
    // Persistent numeric arenas: same topology, changed inputs, and true SoA keys.
    std::vector<AdaptiveFactor> floating;
    for(std::size_t i=0;i<scopes.size();++i) {
        Factor factor{scopes[i],{}};
        for(std::size_t k=0;k<4;++k) factor.entries.emplace(Integer(k),Complex{Real(k+i+1)/8,Real(int(k)-2)/16});
        floating.emplace_back(factor);
    }
    ContractionPlan::FloatSession cache;ContractionPlan::FloatStats cold,warm,changed_stats;
    auto first_float=ContractionPlan::floating_sum(floating,4,1<<20,&cold,&cache);CHECK(first_float);near(*first_float,naive(floating));
    auto second_float=ContractionPlan::floating_sum(floating,4,1<<20,&warm,&cache);CHECK(second_float);near(*second_float,*first_float);
    CHECK(warm.reused_plan);CHECK(warm.reused_nodes>0);CHECK(warm.evaluated_nodes<cold.evaluated_nodes);CHECK(warm.workspace_bytes<=1<<20);
    auto altered=floating;altered[0]=AdaptiveFactor(Factor{{0,1},{{0,0.125f},{1,Complex{0.25f,0.5f}},{2,-0.5f},{3,0.75f}}});
    auto altered_value=ContractionPlan::floating_sum(altered,4,1<<20,&changed_stats,&cache);CHECK(altered_value);near(*altered_value,naive(altered));
    CHECK(changed_stats.reused_plan);CHECK(changed_stats.evaluated_nodes>0);CHECK(changed_stats.reused_nodes>0);
    auto concurrent=std::async(std::launch::async,[&]{return ContractionPlan::floating_sum(floating,4,1<<20,nullptr,&cache);});
    near(*ContractionPlan::floating_sum(altered,4,1<<20,nullptr,&cache),naive(altered));near(*concurrent.get(),naive(floating));
    auto outside=std::async(std::launch::async,[&]{for(unsigned i=0;i<8;++i) near(*ContractionPlan::floating_sum(altered,4,1<<20,nullptr,&cache),naive(altered));});
    Parallel::for_each(24,1,[&](std::size_t i) {const auto& inputs=i%2?altered:floating;near(*ContractionPlan::floating_sum(inputs,4,1<<20,nullptr,&cache),naive(inputs));});
    outside.get();
    std::vector<std::vector<AdaptiveFactor>> key_lanes;
    for(unsigned i=0;i<16;++i) key_lanes.push_back(i%2?altered:floating);
    ContractionPlan::FloatSession soa_cache;
    for(std::size_t lanes:{4,8,16,1,7,15,2,4,16,8}) {
        auto batch=ContractionPlan::floating_batch({key_lanes.begin(),key_lanes.begin()+lanes},0,&soa_cache);CHECK(batch && batch->size()==lanes);
        for(std::size_t lane=0;lane<lanes;++lane) near((*batch)[lane],naive(key_lanes[lane]));
    }
    // Session memoization must distinguish identity, lane count, failure and topology.
    ContractionPlan::FloatSession batch_session;
    ContractionPlan::FloatBatchStats batch_cold,batch_warm,batch_changed;
    std::vector<std::vector<AdaptiveFactor>> repeated(4,floating);
    auto cold_batch=ContractionPlan::floating_batch(repeated,1<<20,&batch_session,&batch_cold);CHECK(cold_batch);
    auto warm_batch=ContractionPlan::floating_batch(repeated,1<<20,&batch_session,&batch_warm);CHECK(warm_batch==cold_batch);
    CHECK(batch_warm.reused_nodes>0);CHECK(batch_warm.evaluated_nodes==0);CHECK(batch_warm.workspace_bytes<=1<<20);
    repeated[1]=altered;
    auto changed_batch=ContractionPlan::floating_batch(repeated,1<<20,&batch_session,&batch_changed);CHECK(changed_batch);
    CHECK(batch_changed.reused_nodes>0);CHECK(batch_changed.evaluated_nodes>0);
    for(std::size_t i=0;i<repeated.size();++i) near((*changed_batch)[i],naive(repeated[i]));
    auto bad=repeated;bad[0][0]=AdaptiveFactor(Factor{{0,1},{{0,Integer(1)<<200}}});
    CHECK(!ContractionPlan::floating_batch(bad,1<<20,&batch_session));
    CHECK(ContractionPlan::floating_batch(repeated,1<<20,&batch_session)==changed_batch);
    std::vector<std::vector<AdaptiveFactor>> overflow(4);
    for(auto& lane:overflow) for(unsigned i=0;i<2;++i)
        lane.emplace_back(Factor{{0,1},{{0,1e30f},{1,1e30f},{2,1e30f},{3,1e30f}}});
    throws<std::overflow_error>([&]{ContractionPlan::floating_batch(overflow,1<<20,&batch_session);});
    auto recovered=overflow;
    for(auto& lane:recovered) for(auto& factor:lane)
        factor=AdaptiveFactor(Factor{{0,1},{{0,0.25f},{1,0.25f},{2,0.25f},{3,0.25f}}});
    const auto recovered_batch=ContractionPlan::floating_batch(recovered,1<<20,&batch_session);CHECK(recovered_batch);
    for(const auto& value:*recovered_batch) near(value,Number(0.25f));
    CHECK(ContractionPlan::floating_batch(repeated,1<<20,&batch_session)==changed_batch);
    auto shared_batch=std::async(std::launch::async,[&]{return ContractionPlan::floating_batch(repeated,1<<20,&batch_session);});
    CHECK(ContractionPlan::floating_batch(std::vector<std::vector<AdaptiveFactor>>(4,floating),1<<20,&batch_session)==cold_batch);
    CHECK(shared_batch.get()==changed_batch);
    for(Real scale:{1.0f,1e-30f,1e30f,std::numeric_limits<Real>::denorm_min()}) {
        Factor f{{0,1,2,3},{}};Number sum=0;
        for(unsigned k=0;k<16;++k) {const Number z(Real(k+1)*scale);f.entries.emplace(k,z);sum=sum+z;}
        std::vector<std::vector<AdaptiveFactor>> lanes(4,std::vector<AdaptiveFactor>{AdaptiveFactor(f)});
        ContractionPlan::FloatBatchStats stats;
        const auto result=ContractionPlan::floating_batch(lanes,1<<20,nullptr,&stats);CHECK(result);
        for(const auto& value:*result) {
            const auto relative=abs((value-sum).complex().real)/std::max(abs(sum.real()),std::numeric_limits<Real>::min());
            CHECK(relative<2e-6f);
        }
        if(scale==1) CHECK(stats.fused_steps>0);
        else CHECK(stats.scaling_fallbacks>0);
    }
    for(std::size_t budget:{512,1024,4096}) {
        ContractionPlan::FloatSession limited;ContractionPlan::FloatBatchStats stats;
        for(unsigned repeat=0;repeat<2;++repeat) {
            const auto result=ContractionPlan::floating_batch(repeated,budget,&limited,&stats);
            if(result) {CHECK(stats.workspace_bytes<=budget);for(std::size_t lane=0;lane<repeated.size();++lane) near((*result)[lane],naive(repeated[lane]));}
        }
    }
    for(Real re:{0.0f,-0.0f,1.0f,-1.0f,0.3f}) for(Real im:{0.0f,-0.0f,1.0f,-1.0f,0.7f}) {
        const auto actual=FloatContractionKernel::seed({re,im});
        const auto expected=finite_complex_product({1,0},{re,im});
        CHECK(std::bit_cast<std::uint32_t>(actual.real)==std::bit_cast<std::uint32_t>(expected.real));
        CHECK(std::bit_cast<std::uint32_t>(actual.imag)==std::bit_cast<std::uint32_t>(expected.imag));
    }
    // Exercise recycled slots and fused lifetimes across changing dependency graphs.
    for(unsigned trial=0;trial<12;++trial) {
        const ContractionPlan::Scopes shapes{{0,1,2,3},{0,1},{1,2},{2,3},{0,3}};
        std::vector<AdaptiveFactor> network;
        for(unsigned i=0;i<2+trial%4;++i) {
            Factor f{shapes[i],{}};
            for(unsigned k=0;k<(1u<<f.variables.size());++k)
                f.entries.emplace(k,Complex{Real(int((k+trial+i)%7)-3)/8,Real(int((2*k+i)%5)-2)/16});
            network.emplace_back(f);
        }
        ContractionPlan::FloatSession memo;
        std::vector<std::vector<AdaptiveFactor>> queries(1+trial%8,network);
        for(unsigned phase=0;phase<3;++phase) {
            if(phase==1) queries.back().back()=AdaptiveFactor(Factor{network.back().variables(),{{0,0.5f}}});
            auto result=ContractionPlan::floating_batch(queries,1<<20,&memo);CHECK(result);
            for(unsigned lane=0;lane<queries.size();++lane) near((*result)[lane],naive(queries[lane]));
        }
    }
    // Classified arity kernels agree with the original finite scalar arithmetic.
    struct DirectProjection {std::size_t at(std::size_t k) const {return k;}};
    for(std::size_t arity:{1,2,3,4,5,33}) for(unsigned kind=0;kind<3;++kind) {
        std::vector<std::vector<Complex>> storage(arity,std::vector<Complex>(16));
        std::vector<const Complex*> pointers;std::vector<FloatTensorClass> classes(arity);
        std::vector<DirectProjection> projections(arity);
        for(std::size_t i=0;i<arity;++i) {
            for(unsigned k=0;k<16;++k) {
                const Complex z=kind==0?Complex{k%3==0?0.0f:k%2?-1.0f:1.0f,0}:
                    kind==1?Complex{0,k%2?-1.0f:1.0f}:Complex{Real(int(k%5)-2)/4,Real(int((k+i)%7)-3)/8};
                storage[i][k]=z;classes[i].observe(z);
            }
            pointers.push_back(storage[i].data());
        }
        std::vector<Complex> output(8);Real largest=0;
        FloatContractionKernel::execute(std::span<const Complex* const>(pointers),std::span<const FloatTensorClass>(classes),projections,2,std::span<Complex>(output),largest);
        for(unsigned k=0;k<8;++k) {
            const auto low=(k&1)|((k&~1u)<<1),high=low|2;
            Complex a{1,0},b{1,0};
            for(std::size_t i=0;i<arity;++i) {a=finite_complex_product(a,storage[i][low]);b=finite_complex_product(b,storage[i][high]);}
            CHECK(output[k].real==a.real+b.real);CHECK(output[k].imag==a.imag+b.imag);
        }
    }
    CHECK(!ContractionPlan::floating_batch({factors,factors})); // exact huge integer networks
    CHECK(!ContractionPlan::floating_batch(key_lanes,1));
    ContractionPlan::FloatStats sliced_stats;
    auto sliced_value=ContractionPlan::floating_sum(altered,1,1<<20,&sliced_stats);CHECK(sliced_value);near(*sliced_value,naive(altered));CHECK(sliced_stats.cuts>0);
    const ContractionPlan::Scopes exchange_scopes{{2,3,7},{1,2,6},{0,2,5},{1,2,5},{0,1,6},{3,4,5},{0,1,2},{1,2,5},{1,4,6},{0,4,7},{1,2,7},{1,3,7}};
    std::vector<AdaptiveFactor> exchange_factors;
    for(const auto& shape:exchange_scopes) {
        Factor factor{shape,{}};for(std::size_t k=0;k<8;++k) factor.entries.emplace(k,0.5f+Real(k%3)/16);
        exchange_factors.emplace_back(factor);
    }
    ContractionPlan::FloatStats exchange_stats;
    const auto exchanged=ContractionPlan::floating_sum(exchange_factors,3,1<<20,&exchange_stats);CHECK(exchanged);CHECK(exchange_stats.exchanged_cuts>0);
    Number exchange_reference=0;
    for(std::size_t key=0;key<256;++key) {
        Number product=1;
        for(const auto& factor:exchange_factors) {
            Integer local=0;for(std::size_t bit=0;bit<factor.variables().size();++bit)
                if((key>>detail::index(factor.variables()[bit]))&1) boost::multiprecision::bit_set(local,bit);
            product=product*factor.at(local);
        }
        exchange_reference=exchange_reference+product;
    }
    near(*exchanged,exchange_reference);
    if(ComputeExecutor::selected()==ComputeBackend::cpu) {
    // Cost-ranked Gray order remains a bijection with one changed bit per step.
    const std::vector<FloatConditioningMemo::Node> memo_nodes{{5,110,1},{10,100,1}};
    const auto memo_layout=FloatConditioningMemo::compile(memo_nodes,4,1,4096);
    const auto no_memo=FloatConditioningMemo::compile(memo_nodes,4,1,0);
    throws<std::invalid_argument>([&]{FloatConditioningMemo::compile(memo_nodes,4,0,4096);});
    CHECK(memo_layout.bytes()<=4096);CHECK(memo_layout.estimated_work()<no_memo.estimated_work());
    CHECK(memo_layout.tables()[1].complete);
    std::set<Integer> assignments;Integer previous_assignment=0;
    for(Integer i=0;i<16;++i) {
        const auto assignment=memo_layout.assignment(i);assignments.insert(assignment);
        if(i!=0) {Integer changed=assignment^previous_assignment;CHECK(changed!=0 && (changed&(changed-1))==0);}
        CHECK(memo_layout.tables()[1].index(assignment)<memo_layout.tables()[1].slots);previous_assignment=assignment;
    }
    CHECK(assignments.size()==16);
    // Four independent triangles yield root tables with overlapping dependencies
    // inside each component, instead of enumerating the full cross product.
    std::vector<AdaptiveFactor> outer_factors;Number component=0;
    for(std::size_t key=0;key<8;++key) {
        Number value=1;
        for(unsigned a=0;a<3;++a) for(unsigned b=a+1;b<3;++b)
            value=value*Number(0.5f+0.125f*(((key>>a)&1)|(((key>>b)&1)<<1)));
        component=component+value;
    }
    for(unsigned c=0;c<4;++c) for(unsigned a=0;a<3;++a) for(unsigned b=a+1;b<3;++b) {
        Factor factor{{c*3+a,c*3+b},{}};
        for(unsigned k=0;k<4;++k) factor.entries.emplace(k,0.5f+0.125f*k);
        outer_factors.emplace_back(factor);
    }
    const Number outer_reference=component*component*component*component;
    ContractionPlan::FloatSession outer_cache;ContractionPlan::FloatStats outer_cold,outer_warm;
    auto outer_value=ContractionPlan::floating_sum(outer_factors,1,1<<20,&outer_cold,&outer_cache);CHECK(outer_value);near(*outer_value,outer_reference);
    CHECK(outer_cold.outer_contraction);CHECK(outer_cold.evaluated_assignments<outer_cold.assignments);CHECK(outer_cold.workspace_bytes<=1<<20);
    near(*ContractionPlan::floating_sum(outer_factors,1,1<<20,&outer_warm,&outer_cache),outer_reference);
    CHECK(outer_warm.reused_plan);CHECK(outer_warm.workspace_bytes<=1<<20);
    outer_factors[0]=AdaptiveFactor(Factor{{0,1},{{0,1.0f},{1,1.25f},{2,1.5f},{3,1.75f}}});
    near(*ContractionPlan::floating_sum(outer_factors,1,1<<20,nullptr,&outer_cache),outer_reference*Number(2));
    auto outer_async=std::async(std::launch::async,[&]{return ContractionPlan::floating_sum(outer_factors,1,1<<20,nullptr,&outer_cache);});
    near(*ContractionPlan::floating_sum(outer_factors,1,2048),outer_reference*Number(2));
    near(*outer_async.get(),outer_reference*Number(2));
    // Large and tiny disconnected components must retain per-row exponents.
    std::vector<AdaptiveFactor> scaled_outer;
    for(unsigned c=0;c<4;++c) for(unsigned a=0;a<3;++a) for(unsigned b=a+1;b<3;++b) {
        Factor factor{{c*3+a,c*3+b},{}};for(unsigned k=0;k<4;++k) factor.entries.emplace(k,c<2?1e10f:1e-10f);
        scaled_outer.emplace_back(factor);
    }
    auto scaled_value=ContractionPlan::floating_sum(scaled_outer,1,1<<20);CHECK(scaled_value);
    long double scale=1;for(unsigned i=0;i<6;++i) scale*=static_cast<long double>(1e10f)*static_cast<long double>(1e-10f);
    near(*scaled_value,Number(Real(4096*scale)));
    }
    std::vector<Real> interval_input;
    for(Real a:{0.0f,0.5f,-0.3f,1e-38f,1e10f}) for(Real b:{0.0f,-0.5f,0.2f,1e-38f,1e10f})
        interval_input.insert(interval_input.end(),{a,b,b,-a});
    auto bounds=ConditionalMassBatch::evaluate(interval_input,4,false);CHECK(bounds);
    for(std::size_t row=0;row<bounds->size();++row) {
        const auto a=*ExactComplex::from(Number(Complex{interval_input[row*4],interval_input[row*4+1]}));
        const auto b=*ExactComplex::from(Number(Complex{interval_input[row*4+2],interval_input[row*4+3]}));
        for(std::size_t branch=0;branch<2;++branch) {
            const auto mass=branch?(a-b).norm():(a+b).norm();
            CHECK(*exact_decimal((*bounds)[row][branch*2])<=mass);CHECK(*exact_decimal((*bounds)[row][branch*2+1])>=mass);
        }
    }
    auto revision=Carrier::quantum(20).session();revision.gate("h",{0});revision.gate("cx",{0,19});
    const auto snapshot=revision.compile();const auto previous=snapshot.amplitude(0);
    auto next_session=snapshot.session();next_session.gate("x",{19});const auto next=next_session.compile();
    near(snapshot.amplitude(0),previous);near(next.amplitude(0),Number(0));near(next.amplitude(Integer(1)<<19),previous);
    const auto batch_values=snapshot.amplitudes({0,1,Integer(1)<<19,(Integer(1)<<19)|1,0});
    for(std::size_t i=0;i<batch_values.size();++i) near(batch_values[i],snapshot.amplitude(std::vector<Integer>{0,1,Integer(1)<<19,(Integer(1)<<19)|1,0}[i]));
    ComputeExecutor::select(saved_backend);
    auto first=GateLibrary::make("rx",{0},{Real(0.123f)});
    auto second=GateLibrary::make("rx",{Integer(1)<<100},{Real(0.123f)});
    CHECK(first.matrix().data()==second.matrix().data());
    const auto saved=first.matrix();auto adjoint=second.adjoint();
    CHECK(first.matrix()==saved);CHECK(adjoint.matrix().data()!=first.matrix().data());
    throws<std::invalid_argument>([]{GateLibrary::make("rx",{0,1},{Real(0.123f)});});
    throws<std::invalid_argument>([]{GateLibrary::make("cx",{1,1});});
    for(std::size_t i=0;i<280;++i) (void)GateLibrary::make("ry",{1},{Real(i)/1000});
    CHECK(first.matrix()==saved);
    std::vector<Integer> variables{0,1,2,3,4,5};Factor dense{variables,{}};
    for(std::size_t k=0;k<64;++k) dense.entries.emplace(Integer(k),Complex{Real(k%11)/16,Real(k%7)/32});
    auto spectrum=WalshSpectrum::from_sparse(dense,1024);auto restored=spectrum.sparse(1024);
    for(std::size_t k=0;k<64;++k) near(restored.entries.contains(Integer(k))?restored.entries.at(Integer(k)):Number(0),dense.entries.at(Integer(k)));
    auto squared=spectrum.multiplied(spectrum);
    for(std::size_t k=0;k<64;++k) near(squared.at(Integer(k)),dense.entries.at(Integer(k))*dense.entries.at(Integer(k)));
    Factor weights{{0,1},{{0,1},{1,3},{2,2},{3,6}}};
    auto table=DecisionSamplingTable::compile({{weights,{2,0}},{Factor{{0},{{0,1},{1,1}}},{1}}},3);
    CHECK(table);near(Number(table->branch(2,0).probability),Number(Real(0.25f)));
    near(Number(table->branch(0,4).probability),Number(Real(1)/3));
    CHECK(!table->branch(1,0).deterministic);
    auto rare=DecisionSamplingTable::compile({{Factor{{0},{{0,1},{1,Real(1e-20f)}}},{0}}},1);CHECK(!rare);
    auto tiny=DecisionSamplingTable::compile({{Factor{{0},{{0,Real(1e-30f)},{1,Real(3e-30f)}}},{0}}},1);
    CHECK(tiny);near(Number(tiny->branch(0,0).probability),Number(Real(0.25f)));
    auto large_table=DecisionSamplingTable::compile({{Factor{{0},{{0,Integer(1)<<500},{1,Integer(3)<<500}}},{0}}},1);
    CHECK(large_table);near(Number(large_table->branch(0,0).probability),Number(0.25f));
    Factor wide{{0,1,2,3,4,5,6,7},{}};
    for(std::size_t k=0;k<256;++k) wide.entries.emplace(Integer(k),Complex{Real(k%7)/16,Real(k%11)/32});
    auto wide_spectrum=WalshSpectrum::from_sparse(wide,4096);auto wide_restored=wide_spectrum.sparse(4096);
    for(std::size_t k=0;k<256;++k) near(wide_restored.entries.contains(Integer(k))?wide_restored.entries.at(Integer(k)):Number(0),wide.entries.at(Integer(k)));
    auto zero=DecisionSamplingTable::compile({{Factor{{0},{{0,0},{1,0}}},{0}}},1);CHECK(!zero);
    auto session=Carrier::quantum(70).session();
    for(Integer q=0;q<70;++q) session.gate("h",{q});
    const auto distribution=session.compile().distribution();
    ConditionalSampler bulk(distribution,Integer(42)),split(distribution,Integer(42));
    const auto all=bulk.sample(65);auto head=split.sample(17),tail=split.sample(48);
    for(const auto& [key,count]:head.counts) tail.counts[key]+=count;
    CHECK(tail.counts==all.counts);
}
