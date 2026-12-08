#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>
namespace carrier::optimization {
struct PhaseAxisStep {std::uint32_t chunk,peer,axis,mode,axes;};
struct PhaseAxisRequest {std::size_t end,chunk_bits,chunks,tile_bits,skip;bool mixing;};
inline std::vector<PhaseAxisStep> schedule_phase_axes(PhaseAxisRequest r,bool tiled){
    std::vector<PhaseAxisStep> steps;
    auto local=[&](std::size_t q,unsigned mode,std::size_t axes){for(std::size_t c=0;c<r.chunks;++c)steps.push_back({std::uint32_t(c),std::uint32_t(c),std::uint32_t(q),mode,std::uint32_t(axes)});};
    const auto end=std::min(r.chunk_bits,r.end);
    if(tiled){
        const auto fused=std::min(r.tile_bits,end);
        if(fused && !r.skip)local(0,r.mixing?5u:4u,fused);
        for(std::size_t q=std::max(fused,r.skip);q<end;){const auto axes=std::min(r.tile_bits-4,end-q);local(q,r.mixing?12u:11u,axes);q+=axes;}
    }else for(std::size_t q=r.skip;q<end;++q)local(q,r.mixing?2u:0u,0);
    for(std::size_t q=r.chunk_bits;q<r.end;++q)for(std::size_t c=0;c<r.chunks;++c){const auto peer=c^(std::size_t(1)<<(q-r.chunk_bits));if(peer<c)continue;steps.push_back({std::uint32_t(c),std::uint32_t(peer),std::uint32_t(q),r.mixing?7u:6u,0});}
    return steps;
}
using PhaseAxisStrategy=Strategy<Semantic::deferred,Engine::contraction,PhaseAxisRequest,std::vector<PhaseAxisStep>>;
class TiledPhaseAxes final:public PhaseAxisStrategy {public:std::vector<PhaseAxisStep> execute(PhaseAxisRequest r) const override{return schedule_phase_axes(r,true);}};
class ScalarPhaseAxes final:public PhaseAxisStrategy {public:std::vector<PhaseAxisStep> execute(PhaseAxisRequest r) const override{return schedule_phase_axes(r,false);}};
inline const PhaseAxisStrategy& phase_axis_tiles(const Policy& p){static const TiledPhaseAxes tiled;static const ScalarPhaseAxes scalar;return p.enabled("0142")?static_cast<const PhaseAxisStrategy&>(tiled):scalar;}
}
