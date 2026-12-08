#pragma once
#include "carrier/sampling/individual/back/indexed-shot-rng/strategy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <vector>
#include <span>
namespace carrier {
// Compatibility facade. Each shot owns its selected stream; no shared RNG state.
class ShotRandom {
    optimization::SelectedShotStream stream_;
public:
    static bool indexed_mode(optimization::Policy policy={}) {return optimization::indexed_shot_mode(policy);}
    explicit ShotRandom(const optimization::ShotSeed& seed,bool indexed):stream_(optimization::make_shot_stream(seed,indexed)) {}
    std::uint32_t operator()() {return std::visit([](auto& stream){return stream.next();},stream_);}
};
// One type selection per batch; indexed batches store only their small states.
class ShotRandomBatch {
    using Legacy=std::vector<optimization::LegacyShotStream>;
    using Indexed=std::vector<optimization::IndexedShotStream>;
    std::variant<Legacy,Indexed> streams_;
public:
    void reset(std::span<const optimization::ShotSeed> seeds,bool indexed) {
        if(streams_.index()!=std::size_t(indexed)) {
            if(indexed)streams_.emplace<Indexed>();else streams_.emplace<Legacy>();
        }
        std::visit([&](auto& streams){streams.clear();streams.reserve(seeds.size());for(const auto& seed:seeds)streams.emplace_back(seed);},streams_);
    }
    Real uniform(std::size_t i) {
        return std::visit([&](auto& streams)->Real {auto& random=streams[i];Integer bits=0;for(unsigned word=0;word<10;++word){bits<<=32;bits+=random.next();}return Real(bits)/Real(Integer(1)<<320);},streams_);
    }
};

}
