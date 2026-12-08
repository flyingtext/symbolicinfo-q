#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
namespace carrier::optimization {
class OwnedKeyMap final : public StageAction<Semantic::individual,Engine::contraction> {
    bool in_place_;
    static Integer linear(const std::map<std::size_t,Integer>& rows,const Integer& key) {
        Integer result=key;
        for(const auto& [axis,mask]:rows) {
            Integer overlap=mask&key;bool odd=false;
            while(overlap!=0) {odd=!odd;overlap&=overlap-1;}
            const Integer flag=Integer(1)<<axis;
            if(((key&flag)!=0)!=odd) result^=flag;
        }
        return result;
    }
public:
    explicit OwnedKeyMap(const Policy& policy):in_place_(policy.enabled("0038")){}
    static void transform(const Operation& operation,Integer& key,bool inverse=false) {
        if(const auto* a=std::get_if<Affine>(&operation)) {
            key=inverse?Integer(linear(a->inverse_rows,key)^a->inverse_offset):Integer(linear(a->rows,key)^a->offset);return;
        }
        if(const auto* f=std::get_if<Flip>(&operation)) {if((key&f->control)==f->control) key^=detail::bit(f->target);return;}
        const auto& s=std::get<Swap>(operation);
        if((key&s.control)==s.control && ((key&detail::bit(s.first))!=0)!=((key&detail::bit(s.second))!=0)) key^=detail::bit(s.first)|detail::bit(s.second);
    }
    void apply(const Operation& operation,Integer& key,bool inverse=false) const {
        if(in_place_) transform(operation,key,inverse);
        else {Integer copy=key;transform(operation,copy,inverse);key=std::move(copy);}
    }
};
}
