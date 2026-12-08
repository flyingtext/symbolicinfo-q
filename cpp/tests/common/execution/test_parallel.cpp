#include "../../test_support.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <barrier>
#include <set>
#include <thread>
#include "carrier/common/execution/workspace_budget.hpp"
#ifdef __linux__
#include <sys/resource.h>
#include <unistd.h>
#include <fstream>
#endif

void test_parallel() {
    using namespace carrier;
    const auto workers=Parallel::concurrency();
    CHECK(workers>=1);
    if (workers>1) {
        std::barrier ready(static_cast<std::ptrdiff_t>(workers));
        std::mutex mutex;
        std::set<std::thread::id> ids;
        Parallel::for_each(workers,1,[&](std::size_t) {
            { std::lock_guard lock(mutex); ids.insert(std::this_thread::get_id()); }
            ready.arrive_and_wait();
        });
        CHECK(ids.size()==workers);
    }
    std::vector<Integer> nested(workers);
    Parallel::for_each(workers,1,[&](std::size_t i) {
        std::vector<Integer> values(32);
        Parallel::for_each(values.size(),1,[&](std::size_t j){values[j]=Integer(i)*32+j;});
        for (const auto& value:values) nested[i]+=value;
    });
    for (std::size_t i=0;i<workers;++i) CHECK(nested[i]==Integer(i)*1024+496);
    throws<std::runtime_error>([]{Parallel::for_each(32,1,[](std::size_t i){if (i==3) throw std::runtime_error("worker failure");});});
    std::atomic<std::size_t> completed=0;
    Parallel::for_each(32,1,[&](std::size_t){++completed;});
    CHECK(completed==32);
    auto s=Carrier::quantum(3).session();
    s.walsh_transform(7).gate("ry",{1},{Real("0.7")}).gate("cx",{1,2});
    const auto state=s.compile();
    const auto amplitudes=state.amplitudes({7,0,3,7});
    for (std::size_t i=0;i<4;++i) {
        const Integer keys[]={7,0,3,7};
        const auto error=(amplitudes[i]-state.amplitude(keys[i])).complex();
        CHECK(abs(error.real)<Real("1e-75") && abs(error.imag)<Real("1e-75"));
    }
    const auto distribution=state.distribution();
    const std::vector<Predicate> events={Predicate::parity(3),Predicate::subcube(5,1),Predicate::between(2,5)};
    const auto probabilities=distribution.probabilities(events);
    for (std::size_t i=0;i<events.size();++i) CHECK(abs(probabilities[i]-distribution.probability(events[i]))<Real("1e-75"));
    CHECK(state.amplitudes({}).empty());
    throws<std::out_of_range>([&]{state.amplitudes({0,8});});
    auto sampler=state.sampling().sampler(distribution,Integer(91));
    std::map<Integer,Integer> streamed;
    Integer seen=0;
    const auto caller=std::this_thread::get_id();
    const auto samples=sampler.sample(200,[&](const Integer& index,const Integer& key) {
        CHECK(std::this_thread::get_id()==caller); CHECK(index==++seen); ++streamed[key];
    });
    CHECK(streamed==samples.counts); CHECK(seen==200);
    // Exercise large sparse products and Walsh convolution beyond dispatch thresholds.
    Factor a{{0,1,2,3,4,5},{}},b{{6,7,8,9,10,11},{}};
    std::map<Integer,Number> ca,cb;
    for (Integer k=0;k<64;++k) {a.entries[k]=Number(Integer(k+1));b.entries[k]=Number(Integer(k+2));ca[k]=Number(Integer(k+1));cb[k]=Number(Integer(k+2));}
    const auto product=AdaptiveFactor(a).multiplied(AdaptiveFactor(b),{false,false,0,4});
    for (Integer k=0;k<64;++k) CHECK(product.at(k|(k<<6))==Number((k+1)*(k+2)));
    const WalshSpectrum wa(a.variables,ca),wb(a.variables,cb);
    const auto wc=wa.multiplied(wb);
    for (Integer k=0;k<64;++k) CHECK(wc.at(k)==wa.at(k)*wb.at(k));
    const auto transformed=WalshSpectrum::from_sparse(a,65536);
    CHECK(transformed.sparse(65536).entries==a.entries);
    // Parallel batches must follow the serial elimination heuristic, not pick
    // unrelated expensive buckets merely because workers are available.
    auto graph=FactorGraph::born(state.circuit(),{Predicate::subcube(7,3)});
    FactorContraction one_at_a_time(graph),batched(graph);
    while (!one_at_a_time.complete()) one_at_a_time=one_at_a_time.advance(1);
    while (!batched.complete()) batched=batched.advance(64);
    CHECK(one_at_a_time.result()==batched.result());
    CHECK(one_at_a_time.eliminated()==batched.eliminated());
    CHECK(one_at_a_time.peak_entries()==batched.peak_entries());
    CHECK(one_at_a_time.walsh_steps()==batched.walsh_steps());
    CHECK(one_at_a_time.dd_steps()==batched.dd_steps());
#ifdef __linux__
    // Automatic planning must see a worker's address limit, not only host RAM.
    struct rlimit original{};
    CHECK(getrlimit(RLIMIT_AS,&original)==0);
    std::ifstream statm("/proc/self/statm");std::size_t pages=0;statm>>pages;
    const auto used=pages*std::size_t(sysconf(_SC_PAGESIZE));
    struct Restore {struct rlimit value;~Restore(){setrlimit(RLIMIT_AS,&value);}} restore{original};
    auto constrained=original;constrained.rlim_cur=used+(64ULL<<20);
    if(original.rlim_cur!=RLIM_INFINITY) constrained.rlim_cur=std::min(constrained.rlim_cur,original.rlim_cur);
    CHECK(setrlimit(RLIMIT_AS,&constrained)==0);
    const auto memory=WorkspaceBudget::available();
    CHECK(memory && *memory<=(65ULL<<20));
#endif

}
