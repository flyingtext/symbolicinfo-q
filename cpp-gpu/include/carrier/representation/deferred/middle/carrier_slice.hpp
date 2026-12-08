#pragma once
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <memory>
#include "carrier/representation/deferred/middle/diagonal_mixer.hpp"
#include <limits>

namespace carrier {
class SliceGraph;
// Semantic variable/wire identifiers are arbitrary-precision, never array offsets.
struct SlicePort {
    Integer variable;
    std::optional<Integer> wire = {};
    Integer dimension = 2;
    enum class Basis { computational } basis = Basis::computational;
    bool operator==(const SlicePort&) const = default;
};
struct SliceBoundary {
    std::vector<SlicePort> inputs, outputs, parameters;
    void validate() const;
    std::vector<SlicePort> ports() const;
    bool operator==(const SliceBoundary&) const = default;
};
struct SliceContext {
    optimization::Policy policy;
    // Precision is a property of the backend's Real type, not a mutable setting.
    static constexpr int digits = std::numeric_limits<Real>::digits;
    static constexpr int radix = std::numeric_limits<Real>::radix;
    bool operator==(const SliceContext&) const = default;
};
struct SliceOrigin {
    Integer revision = 0;
    std::vector<Integer> operations;
    std::optional<Integer> layer = {};
    std::string_view family = {};
};
struct PhaseSlicePayload { PhasePolynomial phase; std::vector<Integer> support; };
// Diagonal on input ports; all other wires pass through unchanged.
struct DiagonalSlicePayload { Factor factor; };
struct FactorizedSlicePayload { std::vector<Factor> factors; };
// Multiplicative Boolean polynomial on external ports; no hidden sum variables.
struct BoundaryPhaseSlicePayload {
    std::map<Integer,Number> unary;
    std::map<std::pair<Integer,Integer>,Number> binary;
};
struct OperationSlicePayload { std::vector<QuantumOperation> operations; };
// Deferred, open operator IR. This first implementation has Boolean computational
// ports and equally many input/output wires. It is not a CircuitCompileCheckpoint checkpoint.
class CarrierSlice final {
public:
    using Payload = std::variant<BoundaryPhaseSlicePayload, DiagonalMixerSlicePayload, OperationSlicePayload, PhaseSlicePayload, DiagonalSlicePayload, FactorizedSlicePayload, Factor, std::shared_ptr<const SliceGraph>>;
    static CarrierSlice boundary_phase(SliceBoundary, BoundaryPhaseSlicePayload,
        SliceContext = {}, Number scale = 1, std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    static CarrierSlice diagonal_mixer(SliceBoundary, DiagonalMixerSlicePayload,
        SliceContext = {}, Number scale = 1, std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    static CarrierSlice operations(SliceBoundary, std::vector<QuantumOperation>,
        SliceContext = {}, Number scale = 1, std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    static CarrierSlice phase(SliceBoundary, PhasePolynomial, SliceContext = {}, Number scale = 1,
        std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    static CarrierSlice diagonal(SliceBoundary, Factor, SliceContext = {}, Number scale = 1,
        std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    static CarrierSlice tensor(SliceBoundary, Factor, SliceContext = {}, Number scale = 1,
        std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    static CarrierSlice factorized(SliceBoundary, std::vector<Factor>, SliceContext = {}, Number scale = 1,
        std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    static CarrierSlice composite(const SliceGraph&, Number scale = 1,
        std::vector<QuantumOperation> residual = {}, SliceOrigin = {});
    const SliceBoundary& boundary() const { return data_->boundary; }
    const SliceContext& context() const { return data_->context; }
    const Payload& payload() const { return data_->payload; }
    const Number& scale() const { return data_->scale; }
    const std::vector<QuantumOperation>& residual() const { return data_->residual; }
    const SliceOrigin& origin() const { return data_->origin; }
private:
    CarrierSlice(SliceBoundary, Payload, SliceContext, Number, std::vector<QuantumOperation>, SliceOrigin);
    struct Data {
        SliceBoundary boundary;
        Payload payload;
        SliceContext context;
        Number scale;
        std::vector<QuantumOperation> residual;
        SliceOrigin origin;
    };
    std::shared_ptr<const Data> data_;
};
struct SliceNode {
    Integer id;
    CarrierSlice slice;
    std::vector<Integer> after = {};
};
// Immutable node sequence: graph copies share the sequence; rewrites share
// untouched nodes and allocate only changed nodes/dependency lists.
class SliceNodes final {
    using Storage=std::vector<std::shared_ptr<const SliceNode>>;
    static constexpr std::size_t block_size=64;
    using Blocks=std::vector<std::shared_ptr<const Storage>>;
    std::shared_ptr<const Blocks> blocks_;
    std::size_t size_=0;
    explicit SliceNodes(Storage nodes):size_(nodes.size()) {
        Blocks blocks;
        for(std::size_t begin=0;begin<nodes.size();begin+=block_size) {
            const auto end=std::min(nodes.size(),begin+block_size);
            blocks.push_back(std::make_shared<const Storage>(nodes.begin()+begin,nodes.begin()+end));
        }
        blocks_=std::make_shared<const Blocks>(std::move(blocks));
    }
    const std::shared_ptr<const SliceNode>& handle(std::size_t i) const{return (*(*blocks_)[i/block_size])[i%block_size];}
    SliceNodes updated(const std::vector<std::pair<std::size_t,std::shared_ptr<const SliceNode>>>& changes) const {
        auto blocks=*blocks_;std::map<std::size_t,std::shared_ptr<Storage>> detached;
        for(const auto& [i,node]:changes) {
            auto& block=detached[i/block_size];
            if(!block){block=std::make_shared<Storage>(*blocks[i/block_size]);blocks[i/block_size]=block;}
            (*block)[i%block_size]=node;
        }
        auto result=*this;result.blocks_=std::make_shared<const Blocks>(std::move(blocks));return result;
    }
public:
    explicit SliceNodes(std::vector<SliceNode> nodes):SliceNodes([&] {
        Storage storage;storage.reserve(nodes.size());
        for(auto& node:nodes)storage.push_back(std::make_shared<const SliceNode>(std::move(node)));
        return storage;
    }()){}
    class const_iterator {
        const SliceNodes* owner_=nullptr;std::size_t index_=0;
    public:
        using iterator_category=std::forward_iterator_tag;using value_type=SliceNode;
        using difference_type=std::ptrdiff_t;using pointer=const SliceNode*;using reference=const SliceNode&;
        const_iterator()=default;
        const_iterator(const SliceNodes* owner,std::size_t index):owner_(owner),index_(index){}
        reference operator*()const{return (*owner_)[index_];}pointer operator->()const{return &**this;}
        const_iterator& operator++(){++index_;return *this;}
        const_iterator operator++(int){auto old=*this;++*this;return old;}
        bool operator==(const const_iterator&)const=default;
    };
    const SliceNode& operator[](std::size_t i)const{return *handle(i);}
    const SliceNode& front()const{return (*this)[0];}const SliceNode& back()const{return (*this)[size_-1];}
    std::size_t size()const{return size_;}bool empty()const{return !size_;}
    const_iterator begin()const{return {this,0};}const_iterator end()const{return {this,size_};}
private:
    friend class SliceGraph;
};
// Nodes are topologically ordered; ordinary wires have one producer/consumer.
// Parameters may be shared. Internal wire variables are summed in composition.
class SliceGraph final {
public:
    SliceGraph(SliceBoundary, std::vector<SliceNode>, SliceContext = {});
    const SliceBoundary& boundary() const { return boundary_; }
    const SliceNodes& nodes() const { return nodes_; }
    const SliceContext& context() const { return context_; }
    std::vector<Integer> internal_variables() const;
    SliceGraph region(std::size_t begin, std::size_t count) const;
    // Returns a new graph, or throws without changing the source. The rewriting
    // pass must establish functional equivalence; shape equality is not a proof.
    SliceGraph replaced(std::size_t begin, std::size_t count, CarrierSlice) const;
private:
    SliceBoundary boundary_;
    SliceGraph(SliceBoundary,SliceNodes,SliceContext,bool);
    SliceNodes nodes_;
    SliceContext context_;
    Integer next_id_=0;
    struct DependencyIndex;
    std::shared_ptr<const DependencyIndex> dependencies_;
    void index_dependencies();
};
} // namespace carrier
