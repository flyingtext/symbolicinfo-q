#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <cmath>
#include <map>
#include <tuple>
#include <vector>
namespace carrier::optimization {
class NodeIntern final : public StageAction<Semantic::deferred,Engine::representation> {
 bool enabled_;
    std::map<std::pair<Real,Real>,std::vector<std::size_t>> terminals_;
    std::map<Integer,std::size_t> integer_terminals_;
    std::map<std::tuple<Integer,std::size_t,std::size_t>,std::size_t> unique_;
public:
 explicit NodeIntern(const Policy& policy):enabled_(policy.enabled("0073")){}
    template<class Node,class Spend> std::size_t terminal(std::vector<Node>& nodes_,const Number& value,Spend spend) {
        if(!enabled_){spend();const auto id=nodes_.size();nodes_.push_back({-1,0,0,value});return id;}
        const auto* integer=std::get_if<Integer>(&value.value());
        if (integer) {
            spend();
            if (auto found=integer_terminals_.find(*integer); found!=integer_terminals_.end()) return found->second;
            // Integers outside binary32 range cannot equal a finite float. Keep
            // them in the exact index without constructing a floating bucket.
            if(!std::isfinite(integer->convert_to<Real>())) {
                spend();
                const auto id=nodes_.size();nodes_.push_back({-1,0,0,value});
                integer_terminals_.emplace(*integer,id);return id;
            }
        }
        // Index the approximate complex value, but retain exact equality inside
        // each bucket: distinct cpp_int values can round to the same Real.
        const auto scalar=value.complex();
        spend();
        auto& bucket=terminals_[{scalar.real,scalar.imag}];
        for(auto id:bucket) {
            if (integer && nodes_[id].value.is_integer()) continue; // Exact lookup above already missed.
            spend();
            if(nodes_[id].value==value) {
                if (integer) integer_terminals_.emplace(*integer,id);
                return id;
            }
        }
        spend();
        auto id=nodes_.size(); nodes_.push_back({-1,0,0,value}); bucket.push_back(id);
        if (integer) integer_terminals_.emplace(*integer,id);
        return id;
    }
    template<class Node,class Spend> std::size_t branch(std::vector<Node>& nodes_,const Integer& var,std::size_t low,std::size_t high,Spend spend) {
        spend();
        if(low==high) return low;
        if(!enabled_){const auto id=nodes_.size();nodes_.push_back({var,low,high,0});return id;}
        auto key=std::make_tuple(var,low,high);
        if(auto it=unique_.find(key);it!=unique_.end()) return it->second;
        auto id=nodes_.size(); nodes_.push_back({var,low,high,0}); unique_.emplace(std::move(key),id); return id;
    }
};
}
