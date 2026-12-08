#pragma once
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_dag.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
#include "model.hpp"
namespace carrier::demo::sudoku {
using Angles = std::vector<std::array<Real, 2>>;
using Progress = std::function<void(const std::string &, std::size_t, std::size_t)>;
struct ResourceLimit : std::runtime_error {
    using std::runtime_error::runtime_error;
};
enum class SamplingBackend { automatic, dd, walsh };
struct Domain {
    struct Rotation {
        std::size_t target;
        Board controls;
        double angle;
    };
    std::size_t offset, bits, values;
    std::vector<Rotation> rotations;
    Domain(std::size_t offset, std::size_t bits, std::size_t values);
    bool restricted() const { return values < (std::size_t(1) << bits); }
    void prepare(CarrierSession &, bool inverse) const;
    void mix(CarrierSession &, double beta) const;
};
class CostCircuit {
  public:
    std::size_t n = 0;
    std::vector<Domain> domains;
    std::map<Integer, Real> terms;
    static CostCircuit sparse(const Encoding &, const Progress &progress = {});
    Real uniform_energy() const;
    Carrier prepare(const Angles &, bool relative = false, const Progress &progress = {}) const;
};
// Prepared quantum state plus reusable conditional prefixes. SplitMix64 uses
// the same per-shot/bit indices as Rust; RNG positions include forced branches.
class ShotSampler {
  public:
    ShotSampler(const CostCircuit &, const Angles &, SamplingBackend, std::size_t max_nodes,
                const Progress &progress = {});
    std::map<Integer, std::size_t> sample(std::size_t shots, std::uint64_t seed,
                                          const Progress &progress = {});
    std::size_t nodes() const { return nodes_; }

  private:
    using Modes = std::map<Integer, Complex>;
    struct WalshPair {
        Integer mask;
        std::array<Complex, 2> value;
        double bound;
    };
    struct WalshBranch {
        Modes modes;
        std::vector<WalshPair> pairs;
        std::vector<double> suffix;
        std::vector<std::size_t> ranked;
        std::array<std::shared_ptr<WalshBranch>, 2> child;
        Real low = 0;
        bool ready = false;
        std::size_t decisions = 0;
    };
    std::size_t n_, nodes_ = 0, cache_limit_, retained_ = 0;
    std::shared_ptr<const DecisionSamplingTable> table_;
    std::shared_ptr<const DecisionSamplingDag> dag_;
    std::map<std::pair<std::size_t, Integer>, Real> prefix_;
    std::shared_ptr<WalshBranch> walsh_;
    std::array<std::shared_ptr<WalshBranch>, 2> split_eager(WalshBranch &, std::size_t bit);
    std::pair<bool, std::shared_ptr<WalshBranch>> choose(WalshBranch &, std::size_t bit, Real draw);
};
} // namespace carrier::demo::sudoku
