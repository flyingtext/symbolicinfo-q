#include "carrier/common/execution/run_telemetry.hpp"
#include "carrier/contraction/deferred/back/webgpu_dense_contraction.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <bit>
#include "carrier/common/execution/parallel.hpp"
namespace carrier {
std::vector<std::optional<AdaptiveFactor>> WebGpuDenseContraction::apply(
    std::span<const std::vector<AdaptiveFactor>> groups,std::span<const Integer> eliminated,
    const RepresentationPolicy& policy,std::size_t max_axes) {
    if(groups.size()!=eliminated.size()) throw std::invalid_argument("GPU factor batch shape mismatch");
    std::vector<std::optional<AdaptiveFactor>> result(groups.size());
    const auto backend=ComputeExecutor::selected();
    if(backend==ComputeBackend::cpu || (backend==ComputeBackend::automatic && groups.size()<8)) return result;
    // 128 worst-case 65,536-cell jobs fit the 64 MiB value buffer budget.
    for(std::size_t start=0;start<groups.size();start+=128) {
        std::vector<DenseComputeJob> jobs;
        std::vector<std::vector<Integer>> scopes;
        std::vector<std::size_t> indices;
        struct Prepared {DenseComputeJob job;std::vector<Integer> scope;};
        const auto count=std::min(std::size_t(128),groups.size()-start);
        std::vector<std::optional<Prepared>> prepared(count);
        Parallel::for_each(count,1,[&](std::size_t item) {
            const auto index=start+item;
            const auto& inputs=groups[index];
            if(inputs.size()<2 || inputs.size()>256) return;
            std::vector<Integer> scope;
            for(const auto& input:inputs) scope=tensor_detail::joined(scope,input.variables());
            if(scope.empty() || scope.size()>std::min(max_axes,std::size_t(16))) return;
            const auto found=std::lower_bound(scope.begin(),scope.end(),eliminated[index]);
            if(found==scope.end() || *found!=eliminated[index]) return;
            const auto dimension=std::uint32_t(1)<<scope.size();
            if(dimension*inputs.size()>65536) return;
            std::size_t cells=0;bool compatible=true;
            for(const auto& input:inputs) {
                const auto count=std::size_t(1)<<input.variables().size();
                if(input.units()<count/2) {compatible=false;break;}
                cells+=count;
            }
            if(!compatible || cells>65536) return;
            DenseComputeJob job;job.dimension=dimension;job.eliminated_axis=found-scope.begin();
            bool floating=false;
            for(const auto& input:inputs) {
                job.offsets.push_back(job.values.size());
                for(std::size_t key=0;key<(std::size_t(1)<<input.variables().size());++key) {
                    const auto value=input.at(Integer(key));
                    if(value.is_integer()) {
                        const auto& integer=std::get<Integer>(value.value());
                        if(integer < -1 || integer > 1) {compatible=false;break;}
                    } else floating=true;
                    job.values.push_back(value.complex());
                }
                if(!compatible) break;
                std::vector<std::uint32_t> masks(scope.size());
                for(std::size_t axis=0;axis<input.variables().size();++axis)
                    masks[std::lower_bound(scope.begin(),scope.end(),input.variables()[axis])-scope.begin()]=1u<<axis;
                const auto offset=job.projections.size();job.projections.resize(offset+dimension);
                for(std::uint32_t key=1;key<dimension;++key)
                    job.projections[offset+key]=job.projections[offset+(key&(key-1))]|masks[std::countr_zero(key)];
            }
            if(!compatible || !floating) return;
            scope.erase(found);prepared[item]=Prepared{std::move(job),std::move(scope)};
        },policy.optimizations);
        for(std::size_t item=0;item<count;++item) if(prepared[item]) {
            indices.push_back(start+item);scopes.push_back(std::move(prepared[item]->scope));
            jobs.push_back(std::move(prepared[item]->job));
        }
        if(jobs.empty()) continue;
        if(auto outputs=ComputeExecutor::dense(jobs,policy.optimizations)) Parallel::for_each(outputs->size(),1,[&](std::size_t i) {
            Factor factor{std::move(scopes[i]),{}};
            for(std::size_t key=0;key<(*outputs)[i].size();++key) {
                Number value((*outputs)[i][key]);
                if(!value.is_zero()) factor.entries.emplace(Integer(key),std::move(value));
            }
            result[indices[i]]=RunTelemetry::factor_result(AdaptiveFactor(factor).optimized(policy));
        },policy.optimizations);
    }
    return result;
}
}
