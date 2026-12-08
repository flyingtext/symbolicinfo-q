#include "../../test_support.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <future>
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"

void test_sampling() {
    using namespace carrier;
    auto session=Carrier::quantum(2).session();
    session.gate("h",{0}).gate("cx",{0,1});
    auto bell=session.sample(4000,Integer(42));
    CHECK(session.pending().empty());
    CHECK(bell.shots==4000);
    CHECK(bell.counts.size()==2);
    CHECK(bell.counts[0]+bell.counts[3]==4000);
    CHECK(bell.counts[0]>1800 && bell.counts[0]<2200);
    CHECK(bell.probability_queries==3); // Only three distinct visited prefixes.
    CHECK(session.snapshot().sample(4000,Integer(42)).counts==bell.counts);
    auto dist=session.snapshot().distribution();
    ConditionalSampler persistent(dist,Integer(42));
    auto first=persistent.sample(1500), second=persistent.sample(2500);
    CHECK(second.probability_queries==0);
    for (const auto& [key,n]:first.counts) second.counts[key]+=n;
    CHECK(second.counts==bell.counts);
    ConditionalSampler uncached(dist,Integer(42),0);
    ConditionalSampler cached(dist,Integer(42));
    CHECK(uncached.sample(100).counts==cached.sample(100).counts);
    auto conditioned=dist.conditioned(Predicate::parity(1));
    CHECK(ConditionalSampler(conditioned,Integer(0)).sample(50).counts.at(3)==50);
    CHECK(persistent.sample(0).counts.empty());
    throws<std::invalid_argument>([&]{ persistent.sample(-1); });
    throws<std::invalid_argument>([&]{ ConditionalSampler bad(dist,Integer(-1)); });
    CarrierMap single; single.set(0,1);
    auto zero=Carrier({},single).sample(10,Integer(1));
    CHECK(zero.counts.at(0)==10); CHECK(zero.probability_queries==0);
    auto wide=Carrier::quantum(100,Integer(1)<<90).sample(2,Integer(1));
    CHECK(wide.counts.at(Integer(1)<<90)==2);
    CarrierMap map(Layout::automatic());
    map.set(-7,1).set(5,3).set(100,0);
    auto weighted=Carrier({},map).distribution(WeightSemantics::nonnegative_weights);
    auto histogram=ConditionalSampler(weighted,Integer(7)).sample(4000);
    CHECK(histogram.counts.size()==2);
    CHECK(histogram.counts[-7]>850 && histogram.counts[-7]<1150);
    CHECK(histogram.counts[-7]+histogram.counts[5]==4000);
    auto born=Carrier({},map).sample(4000,Integer(7));
    CHECK(born.counts[-7]>300 && born.counts[-7]<500);
    auto complex=Carrier().session();
    complex.set(0,Number(Complex{0,2})).set(1,1);
    auto complex_samples=complex.sample(4000,Integer(9));
    CHECK(complex_samples.counts[0]>3000 && complex_samples.counts[0]<3400);
    auto filtered=Carrier::quantum(2).session();
    filtered.walsh_transform(3).filter(Predicate::parity(3));
    auto filtered_samples=filtered.sample(100,Integer(3));
    CHECK(filtered_samples.counts.size()==2);
    CHECK(filtered_samples.counts[1]+filtered_samples.counts[2]==100);
    auto invalid=Carrier::quantum(1).session();
    invalid.gate("h",{0});
    throws<std::invalid_argument>([&]{ invalid.sample(-1); });
    CHECK(invalid.pending().size()==1);
    throws<std::domain_error>([]{ Carrier().sample(1,Integer(0)); });
    ConditionalSampler shared(dist,Integer(12));
    auto a=std::async(std::launch::async,[&]{ return shared.sample(1000); });
    auto b=std::async(std::launch::async,[&]{ return shared.sample(1000); });
    auto ar=a.get(), br=b.get();
    ConditionalSampler serial(dist,Integer(12));
    auto expected=serial.sample(2000);
    for (const auto& [key,n]:ar.counts) br.counts[key]+=n;
    CHECK(br.counts==expected.counts);
    CHECK(ar.probability_queries+br.probability_queries==3);
    auto frozen=session.snapshot().sampling().sampler(dist,Integer(42));
    session.gate("x",{0}); (void)session.compile();
    CHECK(frozen.sample(4000).counts==bell.counts);
    // Aligned range optimization must retain exact half-open semantics.
    CHECK(dist.probability(Predicate::between(0,2))==dist.marginal(2,0));
    CHECK(dist.probability(Predicate::between(2,4))==dist.marginal(2,2));
    auto general=Carrier::quantum(3).session();
    general.gate("ry",{0},{Real("0.9")}).gate("h",{1}).gate("cx",{0,2})
           .gate("rx",{2},{Real("0.7")}).parity_phase(3,Real("0.4")).gate("h",{0});
    const auto general_distribution=general.compile().distribution();
    const Integer big_seed=(Integer(1)<<140)+17;
    ConditionalSampler general_sampler(general_distribution,big_seed);
    const auto general_samples=general_sampler.sample(8000);
    CHECK(general_samples.counts.size()==8);
    for (Integer key=0; key<8; ++key) {
        const Real measured=Real(general_samples.counts.at(key))/8000;
        CHECK(abs(measured-general_distribution.marginal(7,key))<Real("0.025"));
    }
    CHECK(general_samples.probability_queries==7);
    ConditionalSampler small_cache(general_distribution,big_seed,1);
    ConditionalSampler full_cache(general_distribution,big_seed);
    CHECK(small_cache.sample(50).counts==full_cache.sample(50).counts);
    // Conditional domains and arbitrary-width map keys do not enumerate gaps.
    CarrierMap huge(Layout::automatic());
    huge.set(-(Integer(1)<<100),1).set(Integer(1)<<100,1);
    auto huge_dist=Carrier({},huge).distribution().conditioned(Predicate::between(0,{}));
    auto huge_samples=ConditionalSampler(huge_dist,big_seed).sample(10);
    CHECK(huge_samples.counts.at(Integer(1)<<100)==10);
    CHECK(huge_samples.probability_queries==0);
    // Joint queries agree with separate masses for aligned, unaligned and signed ranges.
    for (const auto& d:{general_distribution,general_distribution.conditioned(Predicate::parity(3)),weighted}) {
        for (const auto& interval:std::vector<std::pair<Integer,Integer>>{{0,8},{0,4},{4,8},{1,7},{-8,6}}) {
            const auto& [lo,hi]=interval;
            const Integer mid=lo+(hi-lo)/2;
            const auto pair=d.probability_split(lo,hi);
            CHECK(abs(pair[0]-d.probability(Predicate::between(lo,mid)))<Real("1e-75"));
            CHECK(abs(pair[1]-d.probability(Predicate::between(mid,hi)))<Real("1e-75"));
        }
    }
    throws<std::invalid_argument>([&]{dist.probability_split(0,1);});
    throws<std::invalid_argument>([&]{dist.probability_split(3,1);});
    // Direct right mass must survive even when subtracting it from one would round away.
    auto rare=Carrier::quantum(1).session();
    rare.gate("ry",{0},{Real("2e-60")});
    const auto rare_pair=rare.compile().distribution().probability_split(0,2);
    CHECK(rare_pair[1]>0);
    CHECK(abs(rare_pair[1]/Real("1e-120")-1)<Real("1e-75"));
    // Rounding left/(left+right) to one is not proof of deterministic support.
    ConditionalSampler rare_uncached(rare.snapshot().distribution(),Integer(42),0);
    CHECK(rare_uncached.sample(8).probability_queries==8);
    CHECK(rare_uncached.sample(8).probability_queries==8);
    // The same 200-qubit regression as float32, with Boost precision preserved.
    auto wide_session=Carrier::quantum(200).session();
    for(Integer q=1;q<200;++q) wide_session.gate("h",{q});
    wide_session.gate("ry",{0},{2*acos(Real(-1))/3});
    const auto wide_distribution=wide_session.compile().distribution();
    const auto absolute=wide_distribution.probability_split(0,2);
    CHECK(absolute[0]>0 && absolute[1]>0);
    const Integer end=Integer(1)<<200;
    for(Integer lower:std::vector<Integer>{0,end-2}) {
        const auto weights=wide_distribution.sampling_split(lower,lower+2);
        CHECK(weights[0]>0 && weights[1]>0);
        CHECK(abs(weights[0]/(weights[0]+weights[1])-Real("0.25"))<Real("1e-75"));
    }
    auto sampled=wide_session.snapshot().sample(128,Integer(321));Integer high=0,total=0;
    for(const auto& [key,count]:sampled.counts) {CHECK(key>=0 && key<end);total+=count;if((key&1)!=0) high+=count;}
    CHECK(total==128);CHECK(high>70 && high<120);

    // An actually impossible parent remains zero; no invented 50/50 fallback.
    auto ghz=Carrier::quantum(200).session();ghz.gate("h",{0});
    for(Integer q=1;q<200;++q) ghz.gate("cx",{0,q});
    const auto ghz_distribution=ghz.compile().distribution();
    const auto impossible=ghz_distribution.sampling_split(Integer(1)<<199,(Integer(1)<<199)+2);
    CHECK(impossible[0]==0 && impossible[1]==0);
    const auto ghz_samples=ghz.snapshot().sample(32,Integer(123));
    CHECK(ghz_samples.counts.size()==2);
    for(const auto& [key,count]:ghz_samples.counts) {CHECK(key==0 || key==end-1);CHECK(count>0);}

    // Connected chain: intermediate products, not only final root products, need scaling.
    std::vector<AdaptiveFactor> chain;
    for(Integer q=0;q<200;++q) chain.emplace_back(Factor{{q,q+1},{{0,Number(Real("1e-3"))},{3,Number(Real("1e-3"))}}});
    ConditionalPlanCache stable(chain,{0},true);
    const auto branch=stable.conditional_split(0,0,0);
    CHECK(branch[0].real()>0);CHECK(branch[0]==branch[1]);
    CHECK(stable.conditional_split(0,0,0)==branch);
    const auto fixed=stable.conditional_split(1,1,0);CHECK(fixed[0].is_zero());CHECK(!fixed[1].is_zero());
    throws<std::logic_error>([&]{(void)stable.mass(0,0);});
    throws<std::logic_error>([&]{(void)stable.split(0,0,0);});

    Factor raw{{0,1},{{0,Number(Real("1e-30"))},{1,Number(Real("2e-30"))},{2,Number(Real("3e-30"))},{3,Number(Real("4e-30"))}}};
    for(const auto& factor:std::vector<AdaptiveFactor>{AdaptiveFactor(raw),AdaptiveFactor(WalshSpectrum::from_sparse(raw,1024)),AdaptiveFactor(DecisionDiagram::from_sparse(raw))}) {
        auto scaled=factor.rescaled();CHECK(scaled.at(3).real()>Real("0.1"));
        for(Integer key=0;key<4;++key) CHECK(abs(scaled.at(key).real()/scaled.at(3).real()-Real(Integer(key+1))/4)<Real("1e-75"));
    }

}
