#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier {
class TemporalSeparatorFront final {
public:
    static bool eligible(const QuantumCircuit& source,const optimization::Policy& policy) {
        if(!policy.enabled("0177") || !policy.enabled("0104"))return false;
        unsigned phases=0;bool intervening=false,multilayer=false;
        std::map<Integer,Integer> parents;
        auto root=[&](Integer wire) {
            parents.try_emplace(wire,wire);
            Integer result=wire;
            while(parents.at(result)!=result)result=parents.at(result);
            while(wire!=result){Integer next=parents.at(wire);parents.at(wire)=result;wire=std::move(next);}
            return result;
        };
        auto join=[&](const Integer& a,const Integer& b){auto first=root(a),second=root(b);if(first!=second)parents.at(second)=first;};
        auto character=[&](Integer mask) {
            if(mask==0)return;
            const Integer first=boost::multiprecision::lsb(mask);
            mask&=mask-1;root(first);
            while(mask!=0){const Integer next=boost::multiprecision::lsb(mask);join(first,next);mask&=mask-1;}
        };
        for(const auto& op:source.operations()) {
            if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
                if(phases && intervening)multilayer=true;
                ++phases;
                for(const auto& [mask,angle]:phase->angles)if(angle!=0)character(mask);
                for(const auto& [mask,angle]:phase->exact_angles)if(!angle.zero())character(mask);
            } else if(const auto* gate=std::get_if<Gate>(&op)) {
                if(phases)intervening=true;
                const auto& targets=gate->targets();
                for(const auto& wire:targets)join(targets.front(),wire);
            }
        }
        // Disconnected components already have a cheaper common execution
        // path. Do not replace it with a whole-register temporal network.
        if(!multilayer || Integer(parents.size())!=source.qubits() || parents.empty())return false;
        const auto first=root(parents.begin()->first);
        for(const auto& [wire,parent]:parents)if(root(wire)!=first)return false;
        return true;
    }
};
}
