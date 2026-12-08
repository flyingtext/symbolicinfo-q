#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/sampling/distribution/back/prefix-request-batch/proxy.hpp"
#include "carrier/sampling/distribution/back/shot_random.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
struct TableLaneRequest {
    const DecisionSamplingTable& table;
    const std::vector<ShotSeed>& seeds;
    std::vector<Integer>& keys;
    std::vector<unsigned char>& deterministic;
    bool indexed;
    Real (*uniform)(ShotRandom&);
    Policy policy;
};
using TableLaneStrategy=Strategy<Semantic::distribution,Engine::sampling,TableLaneRequest,bool>;
class ConditionalShots final : public TableLaneStrategy {
public: bool execute(TableLaneRequest) const override {return false;}
};
class SharedTableLanes final : public TableLaneStrategy {
public: bool execute(TableLaneRequest r) const override {
            const NumericBitOperations bits(r.policy);
            Parallel::for_each((r.keys.size()+31)/32,1,[&](std::size_t group) {
                const auto start=group*32,end=std::min(r.keys.size(),start+32);
                ShotRandomBatch random;random.reset(std::span<const ShotSeed>(r.seeds).subspan(start,end-start),r.indexed);
                std::vector<DecisionSamplingTable::Cursor> cursors;cursors.reserve(end-start);
                for(std::size_t i=start;i<end;++i) {
                    cursors.emplace_back(r.table);
                }
                for(std::size_t bit=r.table.qubits();bit-->0;) {
                    for(std::size_t i=start;i<end;++i) {
                        const auto branch=cursors[i-start].branch(bit);
                        if(!branch.deterministic) r.deterministic[i]=0;
                        const bool high=branch.probability!=1 && (branch.probability==0 || random.uniform(i-start)>=branch.probability);
                        if(high)bits.set(r.keys[i],bit);
                        cursors[i-start].advance(bit,high);
                    }
                }
            },r.policy);
    return true;
}
};
inline const TableLaneStrategy& table_lanes(const Policy& policy) {
    static const SharedTableLanes lanes;static const ConditionalShots conditional;
    return policy.enabled("0088")?static_cast<const TableLaneStrategy&>(lanes):conditional;
}
}
