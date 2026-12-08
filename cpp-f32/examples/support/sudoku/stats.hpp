#pragma once
#include "model.hpp"
namespace carrier::demo::sudoku {
using WeightedKeys = std::vector<std::pair<Integer, Real>>;
struct StreamStats {
    Real energy = 0, success = 0, invalid = 0, conflict = 0, propagation = 0;
    WeightedKeys top, candidates;
    void record(const Encoding &, const Integer &, Real);
};
void sort_probabilities(WeightedKeys &);
struct SearchStats {
    Integer nodes = 0;
    std::size_t backtracks = 0, blocks = 0, retries = 0, reductions = 0, stagnation_reductions = 0,
                fine_restarts = 0, block_growths = 0;
};
} // namespace carrier::demo::sudoku
