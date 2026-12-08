#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
namespace carrier::optimization {
// Static dispatch keeps numeric key loops free of virtual calls.
class ModuloPredicate final : public StageAction<Semantic::individual, Engine::representation> {
public:
    static bool matches(const Modulo& p, const Integer& key, const Policy& policy) {
        if (policy.enabled("0004") && p.modulus > 0 && key >= 0) {
            if (p.remainder < 0 || p.remainder >= p.modulus) return false;
            if (key < p.modulus) return key == p.remainder;
            const Integer mask = p.modulus - 1;
            if ((p.modulus & mask) == 0) return (key & mask) == p.remainder;
        }
        Integer remainder = key % p.modulus;
        if (remainder != 0 && ((remainder < 0) != (p.modulus < 0))) remainder += p.modulus;
        return remainder == p.remainder;
    }
};
}
