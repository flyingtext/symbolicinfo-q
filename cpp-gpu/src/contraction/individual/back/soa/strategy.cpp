#include "contraction/deferred/back/device-buffer-budget/strategy.hpp"
#include "contraction/deferred/back/binary-scale/strategy.hpp"
#include "contraction/deferred/back/workspace-lock-partition/strategy.hpp"
#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#include "carrier/contraction/deferred/back/split-projection/strategy.hpp"
#include "contraction/individual/back/batch-input-share/proxy.hpp"
#include "contraction/individual/back/soa/strategy.hpp"
#include "contraction/deferred/back/last-use/strategy.hpp"
#include "contraction/deferred/back/unary-fusion/command.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/numeric/float_lanes.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <array>
#include <bit>
#include <span>
#include "carrier/common/execution/workspace_budget.hpp"

namespace carrier {
template<std::size_t Width>
std::optional<std::vector<Number>> ContractionPlan::floating_batch_impl(
    const std::vector<std::vector<AdaptiveFactor>>& batches,std::size_t budget,FloatSession* session,FloatBatchStats* stats) {
    using Lanes=FloatBatchLanes<Width>;
    const bool cache_isa=(session?session->optimizations_:optimization::Policy{}).enabled("0055");
    if(stats) {*stats={};stats->soa_width=Width;}
    if(batches.empty()) return std::vector<Number>{};
    if(batches.size()>Width) throw std::invalid_argument("float key batch exceeds selected lanes");
    const auto& factors=batches.front();Scopes scopes;
    for(const auto& factor:factors) {
        if(factor.variables().size()>16) return {};
        scopes.push_back(factor.variables());
    }
    for(const auto& batch:batches) {
        if(batch.size()!=factors.size()) return {};
        for(std::size_t i=0;i<batch.size();++i) if(batch[i].variables()!=scopes[i]) return {};
    }
    using Projection=optimization::SplitAddress;
    struct Instruction {std::size_t axis,mask;std::vector<Projection> projections;};
    struct Cached {
        std::vector<Lanes> cells;
        std::array<std::int64_t,Width> exponents{};
        bool valid=false, floating=false;
    };
    struct Program {
        Scopes original,scopes;ContractionPlan plan;std::size_t budget=0;bool supported=false,committed=false;std::size_t workspace_bytes=0;
        std::vector<std::size_t> sizes,offsets;std::vector<Instruction> instructions;
        std::vector<Cached> cache;
        std::vector<std::vector<std::shared_ptr<const AdaptiveFactor::Storage>>> previous;
        std::vector<unsigned char> changed,skip;
        std::vector<std::size_t> producer;
        std::vector<Lanes> arena;std::vector<std::span<Lanes>> views;std::vector<std::array<std::int64_t,Width>> exponents;
    };
    const optimization::WorkspaceLocks workspace_locks(session?session->optimizations_:optimization::Policy{});
    auto lock=workspace_locks.batch(session?&session->mutex_:nullptr,session?&session->batch_mutex_:nullptr);
    if(!budget) {if(session) {if(!session->batch_budget_) session->batch_budget_=WorkspaceBudget::automatic(session?session->optimizations_:optimization::Policy{});budget=session->batch_budget_;} else budget=WorkspaceBudget::automatic(session?session->optimizations_:optimization::Policy{});}
    if(session && session->batch_width_!=Width) {session->batch_program_.reset();session->batch_width_=Width;}
    auto prepared=session?std::static_pointer_cast<Program>(session->batch_program_):nullptr;
    const bool reused=prepared && prepared->original==scopes && prepared->budget==budget;
    if(!reused) {prepared=std::make_shared<Program>();prepared->original=scopes;prepared->budget=budget;prepared->scopes=scopes;}
    auto& plan=prepared->plan;auto& sizes=prepared->sizes;
    optimization::BatchInputProxy<Width,Program> sharing(*prepared,session?session->optimizations():optimization::Policy{},stats);
    auto identity=[&](std::size_t lane,std::size_t input){return batches[lane][input].value_;};
    scopes=prepared->scopes;
    if(!reused) {
    if(session) session->batch_program_=prepared;
    plan=compile(scopes,{},session?session->optimizations_:optimization::Policy{});
    // Like the Rust SoA executor, sliced plans retain their dedicated workers.
    if(plan.width()>22) return {};
    const auto count=factors.size()+plan.steps_.size();
    auto last=optimization::last_uses(count,plan.steps_,plan.outputs_,factors.size(),count,count);sizes.resize(count);
    for(const auto& step:plan.steps_) {
        std::vector<Integer> scope;
        for(auto input:step.inputs) scope=tensor_detail::joined(scope,scopes[input]);
        std::erase(scope,step.variable);scopes.push_back(std::move(scope));
    }
    for(std::size_t node=0;node<count;++node) sizes[node]=std::size_t(1)<<scopes[node].size();
    // Single-consumer adjacent unary reductions retain the original sum order.
    // Keep the original slots for the rare scaling fallback.
    std::vector<std::vector<std::size_t>> fusion_inputs;for(const auto& step:plan.steps_)fusion_inputs.push_back(step.inputs);
    const auto fusion=optimization::fusion_plan({factors.size(),fusion_inputs,plan.outputs_,sizes},session?session->optimizations_:optimization::Policy{});
    prepared->skip=fusion.skip;prepared->producer=fusion.producer;
    optimization::extend_fused_lifetimes(fusion,plan.steps_,factors.size(),last);
    std::size_t live=0;
    const auto releases=optimization::release_schedule(last,count);
    for(std::size_t node=0;node<count;++node) {
        live+=sizes[node];if(live>budget/sizeof(Lanes)) return {};
        for(auto input:releases[node]) live-=sizes[input];
    }

    auto allocator=optimization::arena_allocator(session?session->optimizations_:optimization::Policy{},false,0,budget/sizeof(Lanes));
    for(std::size_t node=0;node<count;++node) {
        const auto offset=allocator->reserve(sizes[node]);if(!offset)return {};
        prepared->offsets.push_back(*offset);
        for(auto input:releases[node])allocator->release(prepared->offsets[input],sizes[input]);
    }
    const auto cells=allocator->cells();
    if(cells>budget/sizeof(Lanes)) return {};
    prepared->arena.resize(cells);prepared->exponents.resize(count);
    for(std::size_t s=0;s<plan.steps_.size();++s) {
        const auto node=factors.size()+s;const auto& step=plan.steps_[s];
        auto domain=scopes[node];domain.insert(std::lower_bound(domain.begin(),domain.end(),step.variable),step.variable);
        const auto axis=std::size_t(1)<<(std::lower_bound(domain.begin(),domain.end(),step.variable)-domain.begin()),mask=axis-1;
        std::vector<Projection> projections;
        for(auto input:step.inputs) {
            projections.push_back(optimization::split_projection(session?session->optimizations_:optimization::Policy{}).execute({domain,scopes[input]}));
        }
        prepared->instructions.push_back({axis,mask,std::move(projections)});
    }
    sharing.allocate(sizes,cells,budget,session!=nullptr,factors.size());
    prepared->supported=true;
    prepared->scopes=scopes;
    }
    if(!prepared->supported) return {};
    if(stats) stats->workspace_bytes=prepared->workspace_bytes;
    const auto count=factors.size()+plan.steps_.size();
    auto& exponents=prepared->exponents;std::fill(exponents.begin(),exponents.end(),std::array<std::int64_t,Width>{});
    auto& values=prepared->views;values.clear();values.reserve(count);
    for(std::size_t node=0;node<count;++node) values.emplace_back(prepared->arena.data()+prepared->offsets[node],sizes[node]);
    sharing.begin(batches.size(),factors.size(),plan.steps_,identity);
    auto restore=[&](std::size_t node){return sharing.restore(node,values,exponents);};
    auto retain=[&](std::size_t node){sharing.retain(node,values,exponents);};
    bool floating=false;
    for(std::size_t i=0;i<factors.size();++i) {
        auto& cached=prepared->cache[i];
        if(restore(i)) {floating|=cached.floating;continue;}
        if(!sharing.extract(i,batches.size(),values[i],identity,[&](std::size_t lane,std::size_t input,std::size_t key){return batches[lane][input].at(Integer(key));}))return {};
        floating|=cached.floating;retain(i);
    }
    if(!floating) return {};
    auto seed=[](Lanes value) {
        for(std::size_t lane=0;lane<Width;++lane)
            if(value.real[lane]==0 && value.imag[lane]==0) value.real[lane]=value.imag[lane]=0;
        return value;
    };
    auto cell=[&](std::size_t s,std::size_t key) {
        const auto& step=plan.steps_[s];const auto& instruction=prepared->instructions[s];
        const auto low=(key&instruction.mask)|((key&~instruction.mask)<<1),high=low|instruction.axis;
        Lanes a=seed(values[step.inputs[0]][instruction.projections[0].at(low)]);
        Lanes b=seed(values[step.inputs[0]][instruction.projections[0].at(high)]);
        for(std::size_t j=1;j<step.inputs.size();++j) {
            a=Lanes::multiply(a,values[step.inputs[j]][instruction.projections[j].at(low)],cache_isa);
            b=Lanes::multiply(b,values[step.inputs[j]][instruction.projections[j].at(high)],cache_isa);
        }
        for(std::size_t lane=0;lane<Width;++lane) {a.real[lane]+=b.real[lane];a.imag[lane]+=b.imag[lane];}
        return a;
    };
    auto execute=[&](std::size_t s,bool fused) {
        const auto node=factors.size()+s;const auto& step=plan.steps_[s];
        const auto producer=prepared->producer[s];
        const auto& inputs=fused?plan.steps_[producer].inputs:step.inputs;
        exponents[node]={};
        for(auto input:inputs) for(std::size_t lane=0;lane<batches.size();++lane) exponents[node][lane]+=exponents[input][lane];
        std::array<Real,Width> largest{},inner_largest{};
        const optimization::OutputFacts collector(session?session->optimizations_:optimization::Policy{});
        auto observe=[&](const Lanes& out){for(std::size_t lane=0;lane<batches.size();++lane)
            largest[lane]=std::max({largest[lane],std::abs(out.real[lane]),std::abs(out.imag[lane])});};
        const auto& instruction=prepared->instructions[s];
        for(std::size_t key=0;key<sizes[node];++key) {
            Lanes out;
            if(fused) {
                out=optimization::fused_lane_value(key,instruction.mask,instruction.axis,batches.size(),instruction.projections[0],
                    [&](std::size_t index){return cell(producer,index);},seed,inner_largest);
            } else out=cell(s,key);
            values[node][key]=out;
            collector.write_with(out,observe);
        }
        collector.finish_with(values[node],observe);
        if(fused && !optimization::safe_fused_scale(inner_largest,batches.size()))return false;
        const optimization::BinaryScaleStrategy scaling(session?session->optimizations_:optimization::Policy{});
        for(std::size_t lane=0;lane<batches.size();++lane) {
            if(!std::isfinite(largest[lane])) throw std::overflow_error("float batch overflow");
            scaling.lane(values[node],lane,largest[lane],exponents[node][lane]);
        }
        return true;
    };
    for(std::size_t s=0;s<plan.steps_.size();++s) {
        const auto node=factors.size()+s;
        if(prepared->skip[s] || restore(node)) continue;
        if(prepared->producer[s]!=count) {
            if(!execute(s,true)) {if(stats) ++stats->scaling_fallbacks;execute(prepared->producer[s],false);execute(s,false);}
            else if(stats) ++stats->fused_steps;
        } else execute(s,false);
        retain(node);
    }
    Lanes product;product.real.fill(1);std::array<std::int64_t,Width> exponent{};
    for(auto root:plan.outputs_) {
        product=Lanes::multiply(product,values[root][0],cache_isa);
        for(std::size_t lane=0;lane<batches.size();++lane) exponent[lane]+=exponents[root][lane];
    }
    std::vector<Number> result;
    for(std::size_t lane=0;lane<batches.size();++lane) {
        if(exponent[lane]>std::numeric_limits<int>::max()) throw std::overflow_error("float batch exponent overflow");
        if(exponent[lane]<std::numeric_limits<int>::min()) result.emplace_back(Real(0));
        else result.emplace_back(Complex{std::ldexp(product.real[lane],int(exponent[lane])),std::ldexp(product.imag[lane],int(exponent[lane]))});
    }
    sharing.commit(batches.size(),factors.size(),identity);
    return result;
}
}

namespace carrier::optimization {
std::optional<std::vector<Number>> SoaBatch::execute(BatchRequest r) const {
    if(r.batches.size()<=4)return ContractionPlan::floating_batch_impl<4>(r.batches,r.budget,r.session,r.stats);
    if(r.batches.size()<=8)return ContractionPlan::floating_batch_impl<8>(r.batches,r.budget,r.session,r.stats);
    return ContractionPlan::floating_batch_impl<16>(r.batches,r.budget,r.session,r.stats);
}
std::optional<std::vector<Number>> ScalarKeys::execute(BatchRequest r) const {
    std::vector<Number> result;result.reserve(r.batches.size());
    for(const auto& batch:r.batches) {
        ContractionPlan::FloatStats stats;
        auto value=ContractionPlan::floating_sum(batch,DeviceBufferBudget::scope_limit(ComputeExecutor::selected()),r.budget,&stats,r.session,nullptr,false);
        if(r.stats) {
            ++r.stats->scalar_keys;
            r.stats->reused_nodes+=stats.reused_nodes;
            r.stats->evaluated_nodes+=stats.evaluated_nodes;
            r.stats->workspace_bytes=std::max(r.stats->workspace_bytes,stats.workspace_bytes);
        }
        if(!value)return {};
        result.push_back(std::move(*value));
    }
    return result;
}
}
