#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <algorithm>

namespace carrier::optimization {
class DeferredGateValidation final : public StageAction<Semantic::deferred, Engine::representation> {
public:
    static bool phase(std::string_view name) {
        return name == "gphase" || name == "rz" || name == "rzz" || name == "p" ||
            name == "u1" || name == "phase" || name == "cp" || name == "cu1" ||
            name == "cphase" || name == "crz";
    }
    static void validate(std::string_view name, const std::vector<Integer>& q, const std::vector<Real>& p) {
        if (name == "CX") name = "cx";
        if (name == "phase") name = "p";
        if (name == "cphase") name = "cp";
        const auto& catalog = GateLibrary::catalog();
        auto it = std::find_if(catalog.begin(), catalog.end(), [&](const auto& g) { return g.name == name; });
        if (name != "gphase" && it == catalog.end()) throw std::invalid_argument("unknown gate name");
        const Integer nq = name == "gphase" ? Integer(0) : it->qubits;
        const Integer np = name == "gphase" ? Integer(1) : it->parameters;
        if (Integer(q.size()) != nq || Integer(p.size()) != np)
            throw std::invalid_argument("gate argument count mismatch");
        for (std::size_t i = 0; i < q.size(); ++i) {
            if (q[i] < 0) throw std::invalid_argument("negative gate target");
            for (std::size_t j = 0; j < i; ++j)
                if (q[i] == q[j]) throw std::invalid_argument("duplicate gate target");
        }
        for (const auto& angle : p) (void)Number(angle);
    }
};
}
