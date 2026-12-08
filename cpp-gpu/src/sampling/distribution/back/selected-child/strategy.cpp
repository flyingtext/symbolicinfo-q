#include "sampling/distribution/back/selected-child/strategy.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
namespace carrier {
std::shared_ptr<LazyProductBranch> LazyProductBranch::selected_child(bool high, bool* created) const {
    if(created) *created=false;
    if(!prefix_ || bit_==0) return {};
    {std::lock_guard lock(mutex_);if(children_[high]) return children_[high];}
    auto coefficients=coefficients_;
    for(std::size_t i=0;i<coefficients.size();++i) coefficients[i]=coefficients[i]*source_->terms_[i].wires[bit_][high];
    const Integer flag=Integer(1)<<bit_;
    auto result=std::shared_ptr<LazyProductBranch>(new LazyProductBranch(source_,mask_|flag,high?Integer(pattern_|flag):pattern_,bit_-1,std::move(coefficients),optimizations_));
    const auto units=result->pairs_.size()+result->coefficients_.size()+1;
    std::lock_guard lock(mutex_);if(children_[high]) return children_[high];
    auto retained=source_->retained_units_.load();
    while(units<=65536-std::min<std::size_t>(65536,retained))
        if(source_->retained_units_.compare_exchange_weak(retained,retained+units)) {children_[high]=result;break;}
    if(created) *created=true;
    return result;
}
}
namespace carrier::optimization {
std::shared_ptr<LazyProductBranch> SelectedChild::execute(ChildRequest r) const {return r.parent.selected_child(r.high,r.created);}
}
