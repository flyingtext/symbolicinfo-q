#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/dense-phase-coefficients/strategy.hpp"
#include "carrier/representation/deferred/front/session_operation.hpp"

namespace carrier::optimization {
class ParityPhaseBatch final : public StageAction<Semantic::deferred, Engine::representation> {
public:
    static std::vector<SessionOperation> execute(const std::vector<SessionOperation>& source,
                                                const Integer& width, const Policy& policy) {
        std::vector<SessionOperation> out, permutation;
        PhasePolynomial phase;
        std::map<Integer, Integer> rows;
        DensePhaseCoefficients coefficients;
        coefficients.configure(width, policy);
        const bool enabled = policy.enabled("0174");
        auto row = [&](const Integer& q) -> Integer {
            auto it = rows.find(q);
            return it == rows.end() ? detail::bit(q) : it->second;
        };
        auto map = [&](Integer mask) {
            if (rows.empty()) return mask;
            Integer result = 0;
            while (mask != 0) {
                Integer q = boost::multiprecision::lsb(mask);
                result ^= row(q);
                mask &= mask - 1;
            }
            return result;
        };
        auto flush = [&] {
            coefficients.each([&](const Integer& m, const Real& a) {
                phase.angles.emplace_hint(phase.angles.end(), m, a);
            });
            coefficients = DensePhaseCoefficients{};
            coefficients.configure(width, policy);
            if (!phase.angles.empty() || !phase.exact_angles.empty()) out.emplace_back(std::move(phase));
            phase = {};
            bool closed = true;
            for (const auto& [q, r] : rows) if (r != detail::bit(q)) closed = false;
            // F(x) followed by the residual linear map equals the original CX/phase block.
            // An open network is retained in its original order; only an identity is removed.
            if (!closed) for (const auto& op : permutation) out.push_back(op);
            rows.clear();
            permutation.clear();
        };
        auto validate_mask = [&](const Integer& mask) {
            if (mask < 0 || (mask >> detail::index(width)) != 0)
                throw std::out_of_range("Fourier mask outside register");
        };
        for (const auto& op : source) {
            if (const auto* cx = std::get_if<DeferredCX>(&op)) {
                if (cx->control < 0 || cx->target < 0 || cx->control == cx->target)
                    throw std::invalid_argument("invalid CX targets");
                if (cx->control >= width || cx->target >= width)
                    throw std::out_of_range("gate target outside register");
                if (!enabled) {
                    flush();
                    out.emplace_back(Gate::cx(cx->control, cx->target, policy));
                    continue;
                }
                rows[cx->target] = row(cx->target) ^ row(cx->control);
                permutation.push_back(op);
            } else if (const auto* p = std::get_if<PhasePolynomial>(&op); p && enabled) {
                for (const auto& [mask, a] : p->angles) {
                    validate_mask(mask);
                    (void)Number(a);
                    coefficients.add(map(mask), a);
                }
                for (const auto& [mask, a] : p->exact_angles) {
                    validate_mask(mask);
                    auto& value = phase.exact_angles[map(mask)];
                    value = value + a;
                }
            } else {
                flush();
                out.push_back(op);
            }
        }
        flush();
        for (auto& op : out) if (const auto* cx = std::get_if<DeferredCX>(&op))
            op = Gate::cx(cx->control, cx->target, policy);
        return out;
    }
};
}
