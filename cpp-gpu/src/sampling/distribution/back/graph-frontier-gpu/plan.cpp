#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/sampling/distribution/back/shot_random.hpp"
#include <bit>
#include <limits>
namespace carrier {
FrontierComputePlan::FrontierComputePlan(std::vector<std::uint32_t> shape,std::vector<Complex> values,std::uint64_t operations,optimization::Policy policy)
    :metadata(std::move(shape)),coefficients(std::move(values)),work(operations),optimizations(policy) {
    if(metadata.size()<8 || metadata.size()>16384 || !metadata[0] || metadata[0]!=metadata[1] || metadata[1]>(metadata.size()-8)/8)
        throw std::invalid_argument("invalid frontier metadata header");
    std::vector<bool> seen(metadata[0]);std::uint64_t cells=1,peak=1;
    const auto fits=[](std::uint64_t offset,std::uint64_t count,std::size_t size){return offset<=size && count<=size-offset;};
    for(std::size_t i=0;i<metadata[1];++i) {
        const auto* d=metadata.data()+8+i*8;
        if(d[0]>=seen.size() || seen[d[0]] || d[1]>=32 || d[2]>=32 || cells>(std::numeric_limits<std::uint32_t>::max()>>d[2]))
            throw std::invalid_argument("invalid frontier step");
        seen[d[0]]=true;cells<<=d[2];peak=std::max(peak,cells);
        if(cells<2 || (std::uint64_t(1)<<d[1])>=cells || !fits(d[3],std::uint64_t(d[2])*2,coefficients.size()) ||
            !fits(d[5],d[4],metadata.size()) || !fits(d[6],d[4],coefficients.size()) || !fits(d[7],4,coefficients.size()))
            throw std::invalid_argument("invalid frontier offsets");
        for(std::size_t p=0;p<d[4];++p)if(metadata[d[5]+p]>=cells)throw std::invalid_argument("invalid frontier phase mask");
        cells/=2;
    }
    if(cells!=1 || peak!=metadata[2])throw std::invalid_argument("invalid frontier workspace shape");
    for(const auto& value:coefficients)if(!std::isfinite(value.real)||!std::isfinite(value.imag))throw std::invalid_argument("non-finite frontier coefficient");
}

std::shared_ptr<const FrontierComputePlan> ChainPhasePlan::gpu_plan() const {
    std::call_once(gpu_once_,[&] {
        if(frontier_.empty() || frontier_.size()>(16384-8)/8)return;
        struct Builder {std::vector<std::uint32_t> metadata;std::vector<Complex> coefficients;std::uint64_t work=0;};
        auto plan=std::make_unique<Builder>();
        plan->metadata.resize(8+frontier_.size()*8);
        plan->metadata[0]=plan->metadata[1]=frontier_.size();
        std::uint64_t cells=1,peak=1;
        for(std::size_t i=0;i<frontier_.size();++i) {
            const auto& step=frontier_[i];const auto d=8+i*8;
            if(step.qubit>=frontier_.size() || step.position>=32 || step.input.size()>=32 ||
                cells>(std::numeric_limits<std::uint32_t>::max()>>step.input.size()))return;
            cells<<=step.input.size();peak=std::max(peak,cells);
            if(cells<2 || (std::uint64_t(1)<<step.position)>=cells)return;
            if(step.phases.size()>16384-plan->metadata.size())return;
            plan->metadata[d]=step.qubit;plan->metadata[d+1]=step.position;
            plan->metadata[d+2]=step.input.size();plan->metadata[d+3]=plan->coefficients.size();
            for(const auto& input:step.input)plan->coefficients.insert(plan->coefficients.end(),input.begin(),input.end());
            plan->metadata[d+4]=step.phases.size();plan->metadata[d+5]=plan->metadata.size();
            plan->metadata[d+6]=plan->coefficients.size();
            for(const auto& [mask,rotation]:step.phases){if(mask>=cells)return;plan->metadata.push_back(mask);plan->coefficients.push_back(rotation);}
            plan->metadata[d+7]=plan->coefficients.size();plan->coefficients.insert(plan->coefficients.end(),step.output.begin(),step.output.end());
            plan->work+=cells*(step.phases.size()+4);cells/=2;
        }
        plan->metadata[2]=peak;gpu_plan_=std::make_shared<const FrontierComputePlan>(std::move(plan->metadata),std::move(plan->coefficients),plan->work,optimizations_);
    });
    return gpu_plan_;
}
std::size_t ChainPhasePlan::gpu_batch_capacity(std::size_t requested) const {
    if(!requested || ComputeExecutor::selected(optimizations_)==ComputeBackend::cpu)return 0;
    const auto* option=std::getenv("CARRIER_GPU_FRONTIER");
    if(option && std::string_view(option)=="0")return 0;
    const bool forced=option && std::string_view(option)=="1";
    // A first device/pipeline creation can cost far more than a small CPU
    // batch. Do not pay that cold cost for short requests just because their
    // frontier contains many operations. Large requests can amortize it;
    // an already prepared frontier pipeline uses the warm crossover below.
    if(!forced && requested<32768 && ComputeExecutor::statistics().frontier_plan_builds==0)return 0;
    const auto plan=gpu_plan();if(!plan)return 0;
    const auto count=std::min(requested,std::size_t(256));
    // A conservative cold-start crossover; forced mode exists for validation
    // and device calibration. This is not a qubit-count eligibility limit.
    if(!forced && (count<64 || plan->work*count<2000000))return 0;
    // Include both output buffers and worst-case legacy RNG input. Indexed RNG
    // needs only four words; this conservative bound also serves legacy callers.
    const auto random_words=std::max<std::uint64_t>(4,plan->metadata[0]);
    const auto per_shot=std::uint64_t(plan->metadata[2])*sizeof(Complex)*2+
        ((std::uint64_t(plan->metadata[0])+31)/32+1)*8+random_words*4;
    const auto budget=WorkspaceBudget::automatic(optimizations_);
    return std::min<std::size_t>(count,budget>16?(budget-16)/per_shot:0);
}
std::optional<std::vector<Integer>> ChainPhasePlan::sample_gpu(std::span<const std::array<std::uint32_t,4>> seeds,bool indexed) const {
    if(seeds.empty() || seeds.size()>std::numeric_limits<std::uint32_t>::max())return {};
    const auto plan=gpu_plan();if(!plan)return {};
    std::vector<std::uint32_t> random;
    if(indexed){random.reserve(seeds.size()*4);for(const auto& seed:seeds)random.insert(random.end(),seed.begin(),seed.end());}
    else {
        random.reserve(seeds.size()*frontier_.size());
        ShotRandomBatch streams;streams.reset(seeds,false);
        for(std::size_t shot=0;shot<seeds.size();++shot)for(std::size_t q=0;q<frontier_.size();++q)random.push_back(std::bit_cast<std::uint32_t>(streams.uniform(shot)));
    }
    auto packed=ComputeExecutor::sample_frontier(plan,random,seeds.size(),indexed);if(!packed)return {};
    const auto words=(frontier_.size()+31)/32,stride=words+1;
    std::vector<Integer> keys;keys.reserve(seeds.size());
    for(std::size_t shot=0;shot<seeds.size();++shot) {
        if((*packed)[shot*stride+words])return {}; // Underflow/invalid mass retries the original CPU seeds.
        Integer key=0;for(std::size_t word=words;word-->0;){key<<=32;key+=(*packed)[shot*stride+word];}keys.push_back(std::move(key));
    }
    return keys;
}
}
