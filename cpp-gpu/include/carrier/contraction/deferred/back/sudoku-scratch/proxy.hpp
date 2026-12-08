#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <optional>
#include <vector>
#include <cstddef>
namespace carrier::optimization {
struct SudokuMatchingScratch {
    using Board=std::vector<std::size_t>;
    Board matched,order,components;
    std::vector<unsigned char> seen;
    std::vector<Board> edges,reverse;
};
struct SudokuPropagationScratch {
    using Board=std::vector<std::size_t>;
    Board counts,last,supports;
    std::vector<unsigned char> present;
    std::vector<Board> units,reduced;
};
// A call owns a fresh workspace when reuse is disabled; otherwise each thread
// retains capacity. Callers fully initialize every consumed region.
template<class Scratch>
class SudokuWorkspace final : public StageAction<Semantic::deferred,Engine::contraction> {
    std::optional<Scratch> local_;
    Scratch* value_;
public:
    explicit SudokuWorkspace(bool reuse) {
        if(reuse){static thread_local Scratch retained;value_=&retained;}
        else value_=&local_.emplace();
    }
    SudokuWorkspace(const SudokuWorkspace&)=delete;
    SudokuWorkspace& operator=(const SudokuWorkspace&)=delete;
    Scratch& get(){return *value_;}
};
}
