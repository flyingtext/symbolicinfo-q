#pragma once
#include "carrier/common/optimization/flow.hpp"
namespace carrier::optimization {
class SelectiveSubcube final : public StageAction<Semantic::deferred,Engine::representation> {
public:
    template<class Builder,class Conditions> static std::size_t execute(Builder& b,std::size_t root,const Conditions& conditions,const Number& scale,bool selective) {
        if(selective)return b.selected_scale(root,conditions,0,scale);
        auto selector=b.terminal(scale),one=b.terminal(1);
        for(auto it=conditions.rbegin();it!=conditions.rend();++it)
            selector=b.branch(it->first,it->second?one:selector,it->second?selector:one);
        return b.apply(true,root,selector);
    }
};
}
