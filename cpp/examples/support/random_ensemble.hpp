#pragma once
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <bit>
#include <cstdint>
#include <numbers>
#include <ostream>
namespace carrier::demo {
// carrier-random-demo-v1: same SplitMix64 draws and binary32 angle operations as Rust.
class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed):state_(seed) {}
    std::uint64_t next() {
        auto z=(state_+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    std::size_t pick(std::size_t count) {
        const auto n=std::uint64_t(count),threshold=(std::uint64_t(0)-n)%n;
        for(;;) {const auto value=next();if(value>=threshold) return value%n;}
    }
    Real angle() {
        // Preserve the comparison ensemble exactly; subsequent arithmetic is 100-digit.
        const float angle=((static_cast<float>(next()>>40)/16777216.0f)*2.0f-1.0f)*std::numbers::pi_v<float>;
        return Real(angle);
    }
private:
    std::uint64_t state_;
};
struct RandomGate {std::string name;std::vector<Integer> targets;std::vector<Real> angles;std::size_t layer=0;};
inline std::vector<RandomGate> random_ensemble(std::size_t qubits,std::size_t depth,std::uint64_t seed,std::size_t max_controls) {
    if(!qubits || !max_controls || max_controls>4) throw std::invalid_argument("qubits must be positive; max-controls must be 1..4");
    max_controls=std::min(max_controls,qubits-1);SplitMix64 rng(seed);std::vector<RandomGate> gates;
    for(std::size_t layer=0;layer<depth;++layer) {
        for(std::size_t q=0;q<qubits;++q) {
            const char* names[]={"h","rx","ry","rz"};
            const auto choice=rng.pick(4);RandomGate gate{names[choice],{Integer(q)},{}};
            if(choice) gate.angles.push_back(rng.angle());
            gate.layer=layer;gates.push_back(std::move(gate));
        }
        std::vector<Integer> wires(qubits);for(std::size_t q=0;q<qubits;++q) wires[q]=q;
        for(std::size_t i=qubits-1;i>0;--i) std::swap(wires[i],wires[rng.pick(i+1)]);
        for(std::size_t start=0;qubits-start>=2;) {
            const auto controls=std::min(max_controls,qubits-start-1),choice=rng.pick(controls+3);
            const char* names[]={"cx","cz","cp","rzz","ccx","c3x","c4x"};
            const auto width=choice<=3?2:choice-1;
            RandomGate gate{names[choice],{wires.begin()+start,wires.begin()+start+width},{}};
            if(choice==2 || choice==3) gate.angles.push_back(rng.angle());
            gate.layer=layer;gates.push_back(std::move(gate));start+=width;
        }
    }
    return gates;
}
inline void write_ensemble(std::ostream& out,std::size_t qubits,const std::vector<RandomGate>& gates) {
    out<<"{\"ensemble\":\"carrier-random-demo-v1\",\"qubits\":"<<qubits<<",\"gates\":[";
    for(std::size_t i=0;i<gates.size();++i) {
        if(i) out<<',';
        const auto& gate=gates[i];out<<"{\"name\":\""<<gate.name<<"\",\"targets\":[";
        for(std::size_t j=0;j<gate.targets.size();++j) {if(j) out<<',';out<<gate.targets[j];}
        out<<"],\"angle_bits\":[";
        for(std::size_t j=0;j<gate.angles.size();++j) {if(j) out<<',';out<<std::bit_cast<std::uint32_t>(gate.angles[j].convert_to<float>());}
        out<<"]}";
    }
    out<<"]}\n";
}
}
