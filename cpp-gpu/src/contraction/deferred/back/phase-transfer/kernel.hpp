#pragma once
#include "contraction/deferred/back/phase-transfer/command.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <algorithm>
#include <numeric>
namespace carrier::optimization {
template<class Context,class Spectrum,class Buffers>
void upload_phase(Context& context,const Spectrum& spectrum,Buffers& phase_buffers,std::size_t bytes,std::size_t chunk_cells,std::size_t upload_cells,std::vector<Complex>& coefficients,ComputeStatistics& stats,const Policy& policy){
    wgpu::CommandEncoderDescriptor ed=wgpu::Default;
                // Clear on context.device, then upload only occupied runs. Equal masks retain
                // input order so numeric and symbolic contributions sum identically.
                wgpu::raii::CommandEncoder clear=context.device->createCommandEncoder(ed);
                for(auto& chunk:phase_buffers) clear->clearBuffer(*chunk,0,bytes);
                wgpu::CommandBufferDescriptor clear_cd=wgpu::Default;
                wgpu::raii::CommandBuffer cleared=clear->finish(clear_cd);auto raw_clear=*cleared;
                context.queue->submit(1,&raw_clear);
                std::vector<std::size_t> order(spectrum.size());
                std::iota(order.begin(),order.end(),0);
                std::stable_sort(order.begin(),order.end(),[&](auto a,auto b) {
                    return spectrum[a].first<spectrum[b].first;
                });
                std::size_t pending=0,writes=0;
                for(std::size_t next=0;next<order.size();) {
                    const auto first=spectrum[order[next]].first;
                    coefficients.clear();
                    do {
                        const auto& [mask,value]=spectrum[order[next++]];
                        coefficients.resize(std::size_t(mask)-first+1);
                        coefficients[mask-first].real+=value.real;
                        coefficients[mask-first].imag+=value.imag;
                    } while(next<order.size() && spectrum[order[next]].first/chunk_cells==first/chunk_cells &&
                            spectrum[order[next]].first-first<upload_cells &&
                            spectrum[order[next]].first<=first+coefficients.size()+16);
                    const auto uploaded=coefficients.size()*sizeof(Complex);
                    context.queue->writeBuffer(*phase_buffers[first/chunk_cells],std::size_t(first%chunk_cells)*sizeof(Complex),coefficients.data(),uploaded);context.check();
                    stats.upload_bytes+=uploaded;pending+=uploaded;++writes;
                    if(phase_transfer(policy).execute({pending,writes})) {
                        context.queue->submit(0,nullptr);context.device->poll(true,nullptr);context.check();pending=writes=0;++stats.phase_transfer_waits;
                    }
                }

}
}
