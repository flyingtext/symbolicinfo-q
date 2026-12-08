#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <cstddef>
#include <limits>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>
namespace carrier::optimization {
class ApplyMemo final : public StageAction<Semantic::deferred,Engine::representation> {
public:
 using Key=std::tuple<bool,std::size_t,std::size_t>;
 explicit ApplyMemo(bool enabled=true):enabled_(enabled){}
 std::optional<std::size_t> get(const Key& key) const {
  if(!enabled_) return std::nullopt;
  const auto found=values_.find(key);
  return found==values_.end()?std::nullopt:std::optional<std::size_t>(found->second);
 }
 void put(Key key,std::size_t value){if(enabled_) values_.emplace(std::move(key),value);}
private:
 struct Hash {
  std::size_t operator()(const Key& key) const {
   auto [multiply,a,b]=key;return (a*std::size_t(0x9e3779b9u))^(b+std::size_t(multiply)*0x85ebca6bu);
  }
 };
 bool enabled_;
 std::unordered_map<Key,std::size_t,Hash> values_;
};
// Small arenas use bounded direct addressing; large arenas only memoize visited nodes.
class TransferMemo final : public StageAction<Semantic::deferred,Engine::representation> {
public:
    explicit TransferMemo(std::size_t count,bool enabled=true) : enabled_(enabled),dense_(enabled && count<=16384 ? count : 0, missing) {}
    std::optional<std::size_t> get(std::size_t id) const {
        if(!enabled_) return std::nullopt;
        if(!dense_.empty()) return dense_[id]==missing ? std::nullopt : std::optional<std::size_t>(dense_[id]);
        const auto it=sparse_.find(id);
        return it==sparse_.end() ? std::nullopt : std::optional<std::size_t>(it->second);
    }
    void put(std::size_t id,std::size_t value) {
        if(!enabled_) return;
        if(!dense_.empty()) dense_[id]=value;
        else sparse_.emplace(id,value);
    }
private:
    bool enabled_;
    static constexpr auto missing=std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> dense_;
    std::unordered_map<std::size_t,std::size_t> sparse_;
};
}
