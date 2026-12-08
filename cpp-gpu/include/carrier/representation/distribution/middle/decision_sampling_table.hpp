#include "carrier/common/optimization/policy.hpp"
#pragma once
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {class PreparedComponents;}
namespace carrier {
// Sampling-only immutable view. Topology and float32 probabilities have separate
// contiguous storage. Branch lookup requires a prefix reached through live edges.
class DecisionSamplingTable final {
public:
    struct Branch {Real probability;bool deterministic;};
    static std::shared_ptr<const DecisionSamplingTable> compile(
        const std::vector<std::pair<Factor,std::vector<std::size_t>>>& components,std::size_t qubits,optimization::Policy policy={});
    static std::shared_ptr<const DecisionSamplingTable> from_train(const TensorTrain&,optimization::Policy policy={});
    static std::shared_ptr<const DecisionSamplingTable> from_masses(const std::vector<Real>&,optimization::Policy policy={});
    Branch branch(std::size_t bit,const Integer& prefix) const;
    // A cursor owns traversal state, while probabilities remain immutable/shared.
    class Cursor {
        const DecisionSamplingTable* table_;
        std::vector<std::size_t> nodes_;
    public:
        explicit Cursor(const DecisionSamplingTable& table):table_(&table),nodes_(table.components_.size(),1){}
        Branch branch(std::size_t bit) const {
            const auto owner=table_->owners_.at(bit).first;
            const auto index=table_->components_[owner].offset+nodes_[owner];
            if(!table_->flags_[index])throw std::domain_error("sampling cursor reached zero parent");
            return {table_->probabilities_[index],table_->flags_[index]!=3};
        }
        void advance(std::size_t bit,bool high){auto& node=nodes_[table_->owners_.at(bit).first];node=2*node+high;}
    };

    std::size_t qubits() const {return owners_.size();}
    struct GpuView {std::vector<std::uint32_t> topology;std::vector<Real> probabilities;};
    GpuView gpu_view() const;
    std::size_t nodes() const {return probabilities_.size();}
private:
    friend class optimization::PreparedComponents;
    static std::shared_ptr<const DecisionSamplingTable> compile_components(const std::vector<std::pair<Factor,std::vector<std::size_t>>>&,std::size_t,const optimization::Policy&);
    static std::shared_ptr<const DecisionSamplingTable> compile_train(const TensorTrain&,const optimization::Policy&);
    optimization::Policy optimizations_;
    struct Component {std::vector<std::size_t> bits;std::size_t offset;};
    std::vector<Component> components_;
    std::vector<std::pair<std::size_t,std::size_t>> owners_;
    std::vector<Real> probabilities_;
    std::vector<unsigned char> flags_;
};
}
