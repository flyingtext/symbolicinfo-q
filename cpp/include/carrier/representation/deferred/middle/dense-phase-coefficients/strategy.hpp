#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <limits>

namespace carrier::optimization {
// Semantic masks stay arbitrary precision; size_t is only a bounded array offset.
class DensePhaseCoefficients final : public StageAction<Semantic::deferred, Engine::representation> {
    std::map<Integer, Real> sparse_;
    std::vector<Real> dense_;
    std::size_t cells_ = 0;
    bool enabled_ = false;
    Policy policy_;
public:
    void configure(const Integer& width, const Policy& policy) {
        if (!policy.enabled("0175") || width < 0 || width >= Integer(std::numeric_limits<std::size_t>::digits)) return;
        const Integer cells = Integer(1) << detail::index(width);
        if (cells > (Integer(1) << 20)) return;
        cells_ = detail::index(cells);
        enabled_ = true;
        policy_ = policy;
    }
    bool dense() const { return !dense_.empty(); }
    void add(const Integer& mask, const Real& value) {
        if (mask < 0 || (cells_ && mask >= Integer(cells_)))
            throw std::out_of_range("phase mask outside coefficient storage");
        if (dense()) {
            dense_[detail::index(mask)] += value;
            return;
        }
        sparse_[mask] += value;
        if (enabled_ && sparse_.size() >= 32 && sparse_.size() >= cells_ / 4) {
            // Probe available memory only when promotion is actually useful, not at every
            // empty block boundary. The policy is the immutable configuring snapshot.
            if (Integer(cells_) * sizeof(Real) > WorkspaceBudget::automatic(policy_) / 16) {
                enabled_ = false;
                return;
            }
            try {
                std::vector<Real> next(cells_);
                for (const auto& [m, a] : sparse_) next[detail::index(m)] = a;
                dense_.swap(next);
                sparse_.clear();
            } catch (const std::bad_alloc&) {
                enabled_ = false; // Retain the valid sparse representation.
            }
        }
    }
    template<class F> void each(F f) const {
        if (dense()) {
            for (std::size_t i = 0; i < dense_.size(); ++i)
                if (dense_[i] != 0) f(Integer(i), dense_[i]);
        } else {
            for (const auto& [m, a] : sparse_) f(m, a);
        }
    }
    template<class Spectrum> void add_spectrum(Spectrum& spectrum) const {
        if (dense()) {
            for (std::size_t i = 0; i < dense_.size(); ++i) spectrum[i].real += dense_[i];
        } else {
            for (const auto& [m, a] : sparse_) spectrum[detail::index(m)].real += a;
        }
    }
};
}
