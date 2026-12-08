#pragma once
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
namespace optimization {
// Consume a fresh 128-bit seed from the continuing solver RNG, rather than
// restricting each fixed circuit's entire shot batch to 2^32 possibilities.
template<class Random>
carrier::Integer sampling_seed(Random& random) {
    carrier::Integer seed=0;
    for(unsigned i=0;i<4;++i){seed<<=32;seed+=random();}
    return seed;
}
}
