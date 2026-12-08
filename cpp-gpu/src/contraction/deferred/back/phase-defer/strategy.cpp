#include "contraction/deferred/back/phase-defer/strategy.hpp"
#include <algorithm>
#include <limits>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
namespace carrier::optimization {
unsigned DeferredPhaseAxes::execute(PhaseDeferRequest r) const {
 const auto width=r.width,size=r.size,chunk_bits=r.chunk_bits,tile_bits=r.tile_bits;
 const auto streaming=r.streaming,cooperative=r.cooperative;
        unsigned deferred_axes=r.has_keys && width>=10 && r.key_count<=size/64?2:0;
        // Compare saved full-state passes with the exponentially growing point
        // contraction. Prefer the smallest suffix that removes a fused pass.
        if(deferred_axes && width>=20) {
            std::size_t best=std::numeric_limits<std::size_t>::max();
            for(unsigned axes=0;axes<=(cooperative?18u:(streaming?10u:7u));++axes) {
                const auto end=width-axes,local_end=std::min(chunk_bits,end);
                const auto high=local_end>tile_bits?(local_end-tile_bits+tile_bits-5)/(tile_bits-4):0;
                const auto cross=end>chunk_bits?end-chunk_bits:0;
                const auto cost=size*(high+cross)+r.key_count*(std::size_t(1)<<axes)*(cooperative && axes>=8?64:512);
                if(cost<best) {best=cost;deferred_axes=axes;}
            }
        }
        if(const char* value=std::getenv("CARRIER_PHASE_DEFER_AXES")) {
            const std::string_view text(value);
            if(text!="auto") {
                char* end=nullptr;const auto axes=std::strtoul(value,&end,10);
                if(end==value || *end || axes>10)
                    throw std::invalid_argument("CARRIER_PHASE_DEFER_AXES must be auto or 0..10");
                deferred_axes=r.has_keys && width>=10?unsigned(axes):0;
            }
        }
 return deferred_axes;
}
}
