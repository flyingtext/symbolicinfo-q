#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>
namespace carrier::optimization {
class ArenaAllocator : public StageAction<Semantic::deferred,Engine::contraction> {
protected:
    std::size_t cells_,budget_;
    std::optional<std::size_t> append(std::size_t size) {if(size>budget_-cells_)return {};const auto offset=cells_;cells_+=size;return offset;}
    void validate_release(std::size_t offset,std::size_t size) const {if(offset>cells_ || size>cells_-offset)throw std::invalid_argument("arena release outside allocation");}
public:
    ArenaAllocator(std::size_t initial,std::size_t budget):cells_(initial),budget_(budget) {if(initial>budget)throw std::invalid_argument("arena prefix exceeds budget");}
    virtual std::optional<std::size_t> reserve(std::size_t)=0;
    virtual void release(std::size_t,std::size_t)=0;
    std::size_t cells() const {return cells_;}
};
class MonotonicArena final : public ArenaAllocator {
public:
    using ArenaAllocator::ArenaAllocator;
    std::optional<std::size_t> reserve(std::size_t size) override {return append(size);}
    void release(std::size_t offset,std::size_t size) override {validate_release(offset,size);}
};
class BestFitArena final : public ArenaAllocator {
    struct Slot {std::size_t offset,size;};
    bool split_;
    std::vector<Slot> fragments_;
    std::multimap<std::size_t,std::size_t> whole_;
public:
    BestFitArena(std::size_t initial,std::size_t budget,bool split):ArenaAllocator(initial,budget),split_(split) {}
    std::optional<std::size_t> reserve(std::size_t size) override {
        if(!split_) {
            auto found=whole_.lower_bound(size);if(found==whole_.end())return append(size);
            const auto offset=found->second;whole_.erase(found);return offset;
        }
        auto best=fragments_.end();
        for(auto it=fragments_.begin();it!=fragments_.end();++it)if(it->size>=size && (best==fragments_.end() || it->size<best->size))best=it;
        if(best==fragments_.end())return append(size);
        const auto offset=best->offset;best->offset+=size;best->size-=size;if(!best->size)fragments_.erase(best);return offset;
    }
    void release(std::size_t offset,std::size_t size) override {
        validate_release(offset,size);if(!size)return;
        if(split_)fragments_.push_back({offset,size});else whole_.emplace(size,offset);
    }
};
inline std::unique_ptr<ArenaAllocator> arena_allocator(const Policy& policy,bool split,std::size_t initial=0,std::size_t budget=std::numeric_limits<std::size_t>::max()) {
    if(!policy.enabled("0157"))return std::make_unique<MonotonicArena>(initial,budget);
    return std::make_unique<BestFitArena>(initial,budget,split);
}
template<class Steps> std::vector<std::size_t> last_uses(std::size_t nodes,const Steps& steps,const std::vector<std::size_t>& roots,std::size_t offset,std::size_t initial,std::size_t retained_until) {
    std::vector<std::size_t> last(nodes,initial);
    for(std::size_t i=0;i<steps.size();++i)for(auto input:steps[i].inputs)last.at(input)=offset+i;
    for(auto root:roots)last.at(root)=retained_until;return last;
}
inline std::vector<std::vector<std::size_t>> release_schedule(const std::vector<std::size_t>& last,std::size_t count) {
    std::vector<std::vector<std::size_t>> result(count);
    for(std::size_t i=0;i<last.size();++i)if(last[i]<count)result[last[i]].push_back(i);return result;
}
template<class Instructions> std::vector<std::size_t> layer_last_uses(std::size_t nodes,const std::vector<std::vector<std::size_t>>& layers,const Instructions& instructions,const std::vector<std::size_t>& roots) {
    std::vector<std::size_t> last(nodes,0);
    for(std::size_t level=0;level<layers.size();++level)for(auto i:layers[level])if(!instructions[i].skip)
        for(auto input:instructions[i].inputs)last.at(input)=std::max(last.at(input),level);
    for(auto root:roots)last.at(root)=layers.size();return last;
}
}
