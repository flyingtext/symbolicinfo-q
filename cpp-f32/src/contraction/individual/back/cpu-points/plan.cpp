#include "contraction/individual/back/cpu-points/strategy.hpp"
#include "contraction/individual/back/compensated/strategy.hpp"
#include "contraction/individual/back/cpu-mode/strategy.hpp"
#include "contraction/individual/back/rx-distance/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <bit>
#include <set>
namespace carrier {
namespace {Complex mul(const Complex& a,const Complex& b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}}
std::vector<Number> DiagonalMixerKernel::evaluate_points(const std::vector<Integer>& keys) const {
    const auto reduction=optimization::phase_reduction(optimizations_);
    if(layers_.size()>1) prepare_output();
    if(output_ready_.load(std::memory_order_acquire)) {
        std::vector<Number> result;result.reserve(keys.size());
        for(const auto& key:keys) result.emplace_back(result_[detail::index(key)]);
        return result;
    }
    const auto layout=optimization::point_traversal(optimizations_).execute(keys);
    const auto& outputs=layout.outputs;const auto& mapping=layout.mapping;
    const auto weights=optimization::distance_weights(layers_[0].output,optimizations_);
    const bool full=optimization::full_phase_transform({layers_[0].output,std::set<std::size_t>(outputs.begin(),outputs.end()).size(),!weights.empty()},optimizations_);
    if(full) {
        prepare_output();std::vector<Number> result;result.reserve(keys.size());
        for(auto index:mapping) result.emplace_back(result_[outputs[index]]);
        return result;
    }
    prepare_input();
    const auto low_width=std::min<std::size_t>(width_,8),tile=std::size_t(1)<<low_width;
    constexpr std::size_t block=4096,lanes=4;
    const auto blocks=(phased_.size()+block-1)/block;
    std::vector<Number> unique(outputs.size());
    const auto group_width=std::clamp(layout.group_width,std::size_t(1),lanes);
    for(std::size_t first_key=0;first_key<outputs.size();first_key+=group_width) {
        const auto active=std::min(group_width,outputs.size()-first_key);
        std::vector<std::array<Complex,lanes>> low(tile),partial(blocks);
        std::vector<std::array<unsigned char,lanes>> distances(tile);
        if(!weights.empty()) for(std::size_t i=0;i<tile;++i) for(std::size_t lane=0;lane<active;++lane)
            distances[i][lane]=std::popcount((outputs[first_key+lane]&(tile-1))^i);
        if(weights.empty()) for(std::size_t i=0;i<tile;++i) for(std::size_t lane=0;lane<active;++lane) {
            auto& a=low[i][lane];a={1,0};
            for(std::size_t q=0;q<low_width;++q)
                a=mul(a,layers_[0].output[q][2*((outputs[first_key+lane]>>q)&1)+((i>>q)&1)]);
        }
        Parallel::for_each_cooperative(blocks,1,[&](std::size_t b) {
            std::array<Complex,lanes> sum{},correction{},high{};
            std::array<unsigned,lanes> high_distance{};
            const auto end=std::min(phased_.size(),(b+1)*block);
            for(std::size_t first=b*block;first<end;first+=tile) {
                if(!weights.empty()) for(std::size_t lane=0;lane<active;++lane)
                    high_distance[lane]=std::popcount((outputs[first_key+lane]^first)>>low_width);
                if(weights.empty()) for(std::size_t lane=0;lane<active;++lane) {
                    high[lane]={1,0};
                    for(std::size_t q=low_width;q<width_;++q)
                        high[lane]=mul(high[lane],layers_[0].output[q][2*((outputs[first_key+lane]>>q)&1)+((first>>q)&1)]);
                }
                for(std::size_t i=0;i<tile && first+i<end;++i) {
                    const auto& state=phased_[first+i];
                    for(std::size_t lane=0;lane<active;++lane) {
                        const auto value=mul(state,weights.empty()?mul(high[lane],low[i][lane]):
                            weights[high_distance[lane]+distances[i][lane]]);
                        reduction.accumulate(sum[lane],correction[lane],value);
                    }
                }
            }
            partial[b]=std::move(sum);
        },optimizations_);
        reduction.reduce(partial,active);
        for(std::size_t lane=0;lane<active;++lane) unique[first_key+lane]=Number(partial[0][lane]);
    }
    std::vector<Number> result;result.reserve(keys.size());
    for(auto index:mapping) result.push_back(unique[index]);
    return result;
}

}
