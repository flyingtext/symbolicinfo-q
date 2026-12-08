#include "carrier/common/execution/run_telemetry.hpp"
#include "contraction/deferred/back/flat-cells-workspace-reuse/proxy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <bit>
#include "carrier/contraction/deferred/back/webgpu_dense_contraction.hpp"
namespace carrier {
namespace {
std::optional<AdaptiveFactor> small_dense(const std::vector<AdaptiveFactor>& inputs,
    const Integer& eliminated,const RepresentationPolicy& policy,std::size_t max_axes) {
    const optimization::NumberProduct product(policy.optimizations);
    std::vector<Integer> scope;
    for(const auto& input:inputs) scope=tensor_detail::joined(scope,input.variables());
    if(scope.empty() || scope.size()>max_axes || scope.size()>=std::numeric_limits<std::size_t>::digits) return {};
    auto found=std::lower_bound(scope.begin(),scope.end(),eliminated);
    if(found==scope.end() || *found!=eliminated) return {};
    if(inputs.size()<2) return {};
    std::size_t cells=0;
    for(const auto& input:inputs) {
        const auto dimension=std::size_t(1)<<input.variables().size();
        // Extremely sparse constraints are better handled by sparse joins.
        if(input.units()<dimension/2) return {};
        cells+=dimension;
    }
    const auto dimension=std::size_t(1)<<scope.size();
    if(cells>65536 || dimension*inputs.size()>65536) return {};
    struct Workspace {std::vector<Number> inputs,output;std::vector<std::vector<std::size_t>> positions;std::vector<std::size_t> offsets;};
    optimization::WorkspaceLease<Workspace> lease(policy.optimizations);
    auto& workspace=lease.get();
    workspace.inputs.resize(cells);workspace.output.assign(dimension/2,Number(0));
    workspace.positions.resize(inputs.size());workspace.offsets.resize(inputs.size());
    const optimization::OutputFacts collector(policy.optimizations);
    std::size_t offset=0;
    for(std::size_t i=0;i<inputs.size();++i) {
        const auto selected=inputs[i].with_optimizations(policy.optimizations);
        workspace.offsets[i]=offset;auto& positions=workspace.positions[i];positions.clear();
        for(const auto& v:inputs[i].variables()) positions.push_back(std::lower_bound(scope.begin(),scope.end(),v)-scope.begin());
        for(std::size_t key=0;key<(std::size_t(1)<<positions.size());++key) workspace.inputs[offset++]=selected.at(Integer(key));
    }
    const auto erased=static_cast<std::size_t>(found-scope.begin());
    for(std::size_t key=0;key<dimension;++key) {
        Number value=1;
        for(std::size_t i=0;i<inputs.size();++i) {
            const auto local=optimization::gather_address(workspace.positions[i],key);
            value=product(value,workspace.inputs[workspace.offsets[i]+local]);if(value.is_zero()) break;
        }
        const auto out=(key&((std::size_t(1)<<erased)-1))|((key>>(erased+1))<<erased);
        workspace.output[out]=workspace.output[out]+value;
    }
    scope.erase(found);Factor result{std::move(scope),{}};
    for(std::size_t key=0;key<workspace.output.size();++key) if(!workspace.output[key].is_zero()) result.entries.emplace(Integer(key),workspace.output[key]);
    // Copy out before representation selection, which may submit nested work.
    return RunTelemetry::factor_result(AdaptiveFactor(result,policy.optimizations).optimized(policy));
}
}

std::optional<AdaptiveFactor> DenseContraction::apply(const std::vector<AdaptiveFactor>& inputs,
    const Integer& eliminated,const RepresentationPolicy& policy,std::size_t max_axes,bool allow_gpu) {
    if(allow_gpu) {
        auto result=WebGpuDenseContraction::apply(std::span(&inputs,1),std::span(&eliminated,1),policy,max_axes);
        if(result[0]) return std::move(result[0]);
    }
    if(inputs.size()<2) return {};
    if(std::all_of(inputs.begin(),inputs.end(),[](const auto& input){return input.variables().size()<=4;}))
        if(auto small=small_dense(inputs,eliminated,policy,std::min(max_axes,std::size_t(4)))) return small;
    DenseKernel::Scopes scopes;
    std::size_t cells=0;
    for(const auto& input:inputs) {
        if(input.variables().size()>std::min(max_axes,std::size_t(16))) return {};
        const auto count=std::size_t(1)<<input.variables().size();
        if(input.units()<count/2 || cells+count>65536) return {};
        cells+=count;scopes.push_back(input.variables());
    }
    const auto kernel=DenseKernel::compile(scopes,eliminated,max_axes,policy.optimizations);
    if(!kernel) return {};
    // Owning storage remains on this caller. The shared immutable address program
    // can safely execute concurrently; worker tasks never resize caller storage.
    struct Workspace {std::vector<Number> inputs,output;std::vector<std::span<const Number>> views;std::vector<TensorFacts> facts;};
    optimization::WorkspaceLease<Workspace> lease(policy.optimizations);
    auto& workspace=lease.get();
    workspace.inputs.resize(cells);workspace.output.resize(kernel->output_size());workspace.views.resize(inputs.size());
    workspace.facts.assign(inputs.size(),TensorFacts{});
    const optimization::OutputFacts collector(policy.optimizations);
    std::size_t offset=0;
    for(std::size_t i=0;i<inputs.size();++i) {
        const auto selected=inputs[i].with_optimizations(policy.optimizations);
        const auto count=kernel->input_sizes()[i];
        for(std::size_t key=0;key<count;++key) {workspace.inputs[offset+key]=selected.at(Integer(key));collector.write(workspace.facts[i],workspace.inputs[offset+key]);}
        workspace.views[i]=std::span<const Number>(workspace.inputs.data()+offset,count);collector.finish(workspace.facts[i],workspace.views[i]);offset+=count;
    }
    const auto facts=kernel->execute(workspace.views,workspace.output,workspace.facts,policy.optimizations);
    Factor result{kernel->output_scope(),{}};
    for(std::size_t key=0;key<workspace.output.size();++key) if(!workspace.output[key].is_zero())
        result.entries.emplace(Integer(key),workspace.output[key]);
    AdaptiveFactor value(result,policy.optimizations);value.scale_hint_=facts.exponent;
    return RunTelemetry::factor_result(value.optimized(policy));
}
}
