#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
#include <variant>
#include <boost/random/mersenne_twister.hpp>
#include <boost/random/seed_seq.hpp>
namespace carrier::optimization {
using ShotSeed=std::array<boost::random::mt19937::result_type,4>;
class ShotStream : public StageAction<Semantic::individual,Engine::sampling> {
public: virtual std::uint32_t next()=0;
};
class LegacyShotStream final : public ShotStream {
    boost::random::mt19937 engine_;
public:
    explicit LegacyShotStream(const ShotSeed& seed) {boost::random::seed_seq sequence(seed.begin(),seed.end());engine_.seed(sequence);}
    std::uint32_t next() override {return engine_();}
};
class IndexedShotStream final : public ShotStream {
    // xoshiro128** 1.1, Blackman/Vigna (public domain):
    // https://prng.di.unimi.it/xoshiro128starstar.c
    // Keep all four seed words; XOR folding made distinct seeds identical.
    std::array<std::uint32_t,4> state_;
    static std::uint32_t rotate(std::uint32_t x,unsigned k) {return (x<<k)|(x>>(32-k));}
public:
    explicit IndexedShotStream(const ShotSeed& seed)
        :state_{std::uint32_t(seed[0]),std::uint32_t(seed[1]),std::uint32_t(seed[2]),std::uint32_t(seed[3])} {
        // The all-zero state is absorbing; map this one exceptional input.
        if(!(state_[0]|state_[1]|state_[2]|state_[3]))state_[0]=0x9e3779b9u;
    }
    std::uint32_t next() override {
        const std::uint32_t result=rotate(state_[1]*5u,7)*9u;
        const std::uint32_t t=state_[1]<<9;
        state_[2]^=state_[0];state_[3]^=state_[1];state_[1]^=state_[2];state_[0]^=state_[3];
        state_[2]^=t;state_[3]=rotate(state_[3],11);
        return result;
    }
};
using SelectedShotStream=std::variant<LegacyShotStream,IndexedShotStream>;
inline SelectedShotStream make_shot_stream(const ShotSeed& seed,bool indexed) {
    if(indexed)return IndexedShotStream(seed);
    return LegacyShotStream(seed);
}
inline bool indexed_shot_mode(const Policy& policy={}) {
    const auto choice=policy.choice("0059");
    if(choice!=Policy::Choice::inherit)return choice==Policy::Choice::on;
    const auto* value=std::getenv("CARRIER_SAMPLING_RNG");if(!value)return false;
    if(std::string_view(value)=="indexed")return true;
    if(std::string_view(value)=="legacy")return false;
    throw std::invalid_argument("CARRIER_SAMPLING_RNG must be legacy or indexed");
}
}
