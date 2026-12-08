#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include <set>
#include <stdexcept>
#include <algorithm>

namespace carrier {
namespace {
using Ports = std::map<Integer, SlicePort>;
Ports indexed(const std::vector<SlicePort>& ports) {
    Ports result;
    for (const auto& port : ports) {
        if (port.variable < 0 || (port.wire && *port.wire < 0) || port.dimension != 2 ||
            port.basis != SlicePort::Basis::computational || !result.emplace(port.variable, port).second)
            throw std::invalid_argument("invalid or duplicate slice port");
    }
    return result;
}
void operations_valid(const std::vector<QuantumOperation>& ops, std::size_t width) {
    if (ops.empty()) return;
    (void)QuantumCircuit(Integer(std::max(std::size_t(1), width))).appended_many(ops);
    if (!width) for (const auto& op : ops) {
        if(const auto* c=std::get_if<ControlledGate>(&op);c && !c->support().empty())throw std::invalid_argument("non-scalar controlled gate on scalar slice");
        if (const auto* gate = std::get_if<Gate>(&op); gate && !gate->targets().empty())
            throw std::invalid_argument("non-scalar gate on scalar slice");
        auto zero_masks = [](const auto& terms) {
            for (const auto& [mask, value] : terms) { (void)value;
                if (mask != 0) throw std::invalid_argument("non-scalar phase");
            }
        };
        if (const auto* phase = std::get_if<PhasePolynomial>(&op)) {
            zero_masks(phase->angles); zero_masks(phase->exact_angles);
        }
        if (const auto* walsh = std::get_if<WalshDiagonal>(&op)) zero_masks(walsh->coefficients);
    }
    for (const auto& op : ops) if (const auto* f = std::get_if<QuantumFilter>(&op)) {
        std::visit([&](const auto& event) {
            using T = std::decay_t<decltype(event)>;
            if constexpr (std::is_same_v<T, Parity> || std::is_same_v<T, Subcube>)
                if (event.mask < 0 || (event.mask >> width) != 0)
                    throw std::out_of_range("filter mask outside slice");
        }, f->event.data());
    }
}
void range_valid(std::size_t begin, std::size_t count, std::size_t size) {
    if (!count || begin > size || count > size - begin)
        throw std::out_of_range("invalid slice region");
}
}
std::vector<SlicePort> SliceBoundary::ports() const {
    auto result = inputs;
    result.insert(result.end(), outputs.begin(), outputs.end());
    result.insert(result.end(), parameters.begin(), parameters.end());
    return result;
}
void SliceBoundary::validate() const {
    (void)indexed(ports());
    if (inputs.size() != outputs.size()) throw std::invalid_argument("slice requires paired input/output ports");
}
CarrierSlice::CarrierSlice(SliceBoundary boundary, Payload payload, SliceContext context,
    Number scale, std::vector<QuantumOperation> residual, SliceOrigin origin)
    : data_(std::make_shared<const Data>(Data{std::move(boundary),std::move(payload),
      std::move(context),std::move(scale),std::move(residual),std::move(origin)})) {
    data_->boundary.validate();
    if(data_->origin.revision<0 || std::any_of(data_->origin.operations.begin(),data_->origin.operations.end(),
        [](const Integer& i){return i<0;}))throw std::invalid_argument("invalid slice provenance");
    operations_valid(data_->residual,data_->boundary.outputs.size());
}
CarrierSlice CarrierSlice::diagonal_mixer(SliceBoundary boundary, DiagonalMixerSlicePayload payload,
    SliceContext context, Number scale, std::vector<QuantumOperation> residual, SliceOrigin origin) {
    if(!payload.fallback || payload.input.size()!=boundary.inputs.size())throw std::invalid_argument("invalid mixer payload");
    for(const auto& layer:payload.layers)if(layer.output.size()!=boundary.inputs.size())throw std::invalid_argument("invalid mixer layer width");
    operations_valid(*payload.fallback,boundary.inputs.size());
    return CarrierSlice(std::move(boundary),std::move(payload),std::move(context),std::move(scale),std::move(residual),std::move(origin));
}
CarrierSlice CarrierSlice::operations(SliceBoundary boundary, std::vector<QuantumOperation> ops,
    SliceContext context, Number scale, std::vector<QuantumOperation> residual, SliceOrigin origin) {
    operations_valid(ops, boundary.inputs.size());
    return CarrierSlice(std::move(boundary), OperationSlicePayload{std::move(ops)}, std::move(context),
        std::move(scale), std::move(residual), std::move(origin));
}
CarrierSlice CarrierSlice::phase(SliceBoundary boundary, PhasePolynomial phase, SliceContext context,
    Number scale, std::vector<QuantumOperation> residual, SliceOrigin origin) {
    operations_valid({phase}, boundary.inputs.size());
    Integer support = 0;
    for (const auto& [mask, value] : phase.angles) { (void)value; support |= mask; }
    for (const auto& [mask, value] : phase.exact_angles) { (void)value; support |= mask; }
    std::vector<Integer> positions;
    while (support != 0) {
        positions.emplace_back(boost::multiprecision::lsb(support)); support &= support - 1;
    }
    return CarrierSlice(std::move(boundary), PhaseSlicePayload{std::move(phase), std::move(positions)},
        std::move(context), std::move(scale), std::move(residual), std::move(origin));
}
CarrierSlice CarrierSlice::diagonal(SliceBoundary boundary, Factor factor, SliceContext context,
    Number scale, std::vector<QuantumOperation> residual, SliceOrigin origin) {
    const auto inputs = indexed(boundary.inputs);
    std::set<Integer> scope(factor.variables.begin(), factor.variables.end());
    if (scope.size() != factor.variables.size() || factor.spectrum)
        throw std::invalid_argument("invalid diagonal tensor scope");
    for (const auto& id : scope) if (!inputs.count(id)) throw std::invalid_argument("foreign diagonal input");
    for (const auto& [key, value] : factor.entries) {
        (void)value;
        if (key < 0 || (key >> factor.variables.size()) != 0) throw std::out_of_range("diagonal assignment outside scope");
    }
    return CarrierSlice(std::move(boundary), DiagonalSlicePayload{std::move(factor)}, std::move(context),
        std::move(scale), std::move(residual), std::move(origin));
}
CarrierSlice CarrierSlice::tensor(SliceBoundary boundary, Factor factor, SliceContext context,
    Number scale, std::vector<QuantumOperation> residual, SliceOrigin origin) {
    const auto ports = indexed(boundary.ports());
    std::set<Integer> scope(factor.variables.begin(), factor.variables.end());
    if (scope.size() != factor.variables.size() || scope.size() != ports.size() || factor.spectrum)
        throw std::invalid_argument("boundary tensor requires explicit entries and exact scope");
    for (const auto& id : scope) if (!ports.count(id)) throw std::invalid_argument("foreign tensor variable");
    for (const auto& [key, value] : factor.entries) {
        (void)value;
        if (key < 0 || (key >> factor.variables.size()) != 0) throw std::out_of_range("tensor assignment outside scope");
    }
    return CarrierSlice(std::move(boundary), std::move(factor), std::move(context),
        std::move(scale), std::move(residual), std::move(origin));
}
CarrierSlice CarrierSlice::factorized(SliceBoundary boundary, std::vector<Factor> factors, SliceContext context,
    Number scale, std::vector<QuantumOperation> residual, SliceOrigin origin) {
    const auto ports=indexed(boundary.ports());
    std::map<Integer,std::size_t> occurrences;
    for(const auto& f:factors) {
        std::set<Integer> unique;
        if(f.spectrum)throw std::invalid_argument("factorized slice requires explicit factors");
        for(const auto& v:f.variables) {
            if(v<0 || !unique.insert(v).second)throw std::invalid_argument("invalid factorized variable");
            ++occurrences[v];
        }
        for(const auto& [k,v]:f.entries) {
            (void)v;if(k<0 || (k>>f.variables.size())!=0)throw std::out_of_range("factorized assignment outside scope");
        }
    }
    for(const auto& [v,p]:ports)if(!occurrences.count(v))throw std::invalid_argument("missing factorized boundary");
    for(const auto& [v,count]:occurrences)if(!ports.count(v) && count<2)throw std::invalid_argument("dangling factorized bond");
    return CarrierSlice(std::move(boundary),FactorizedSlicePayload{std::move(factors)},std::move(context),
        std::move(scale),std::move(residual),std::move(origin));
}
CarrierSlice CarrierSlice::composite(const SliceGraph& graph, Number scale,
    std::vector<QuantumOperation> residual, SliceOrigin origin) {
    return CarrierSlice(graph.boundary(), std::make_shared<const SliceGraph>(graph), graph.context(),
        std::move(scale), std::move(residual), std::move(origin));
}
struct SliceGraph::DependencyIndex {
    std::shared_ptr<const DependencyIndex> parent;
    std::map<Integer,std::vector<std::size_t>> entries;
    std::size_t depth=0,begin=0,removed=0;
    void translate(std::vector<std::size_t>& indices)const {
        if(!removed)return;
        for(auto& i:indices)if(i>begin)i=i<=begin+removed?begin:i-removed;
        indices.erase(std::unique(indices.begin(),indices.end()),indices.end());
    }
    std::vector<std::size_t> get(const Integer& id)const {
        if(auto it=entries.find(id);it!=entries.end())return it->second;
        if(!parent)return {};
        auto result=parent->get(id);translate(result);return result;
    }
    void materialize(std::map<Integer,std::vector<std::size_t>>& target)const {
        if(parent) {parent->materialize(target);for(auto& [id,indices]:target)translate(indices);}
        for(const auto& [id,indices]:entries) {if(indices.empty())target.erase(id);else target[id]=indices;}
    }
};
void SliceGraph::index_dependencies() {
    auto index=std::make_shared<DependencyIndex>();
    for(std::size_t i=0;i<nodes_.size();++i)for(const auto& id:nodes_[i].after)index->entries[id].push_back(i);
    dependencies_=std::move(index);
}
SliceGraph::SliceGraph(SliceBoundary boundary, std::vector<SliceNode> nodes, SliceContext context)
    : SliceGraph(std::move(boundary),SliceNodes(std::move(nodes)),std::move(context),true) {}
SliceGraph::SliceGraph(SliceBoundary boundary,SliceNodes nodes,SliceContext context,bool validate)
    : boundary_(std::move(boundary)), nodes_(std::move(nodes)), context_(std::move(context)) {
    // A boundary-checked replacement of an already validated immutable graph
    // preserves untouched wire metadata and topological dependency order.
    if(!validate)return;
    index_dependencies();
    boundary_.validate();
    auto known = indexed(boundary_.ports());
    const auto inputs = indexed(boundary_.inputs), outputs = indexed(boundary_.outputs), parameters = indexed(boundary_.parameters);
    std::set<Integer> ids, available, consumed, produced;
    for (const auto& [id, port] : inputs) { (void)port; available.insert(id); }
    for (const auto& node : nodes_) {
        if(node.id>=next_id_)next_id_=node.id+1;
        if (node.id < 0 || ids.count(node.id) || !(node.slice.context() == context_))
            throw std::invalid_argument("duplicate node or incompatible slice context");
        std::set<Integer> deps;
        for (const auto& dep : node.after)
            if (!ids.count(dep) || !deps.insert(dep).second) throw std::invalid_argument("invalid slice dependency");
        ids.insert(node.id);
        const auto& b = node.slice.boundary();
        for (const auto& port : b.ports()) {
            auto [it, inserted] = known.emplace(port.variable, port);
            if (!inserted && !(it->second == port)) throw std::invalid_argument("inconsistent wire metadata");
        }
        for (const auto& port : b.inputs) {
            if (parameters.count(port.variable) || !available.erase(port.variable) || !consumed.insert(port.variable).second)
                throw std::invalid_argument("unbound input or wire fanout");
        }
        for (const auto& port : b.outputs) {
            if (inputs.count(port.variable) || parameters.count(port.variable) || !produced.insert(port.variable).second)
                throw std::invalid_argument("duplicate wire producer");
            available.insert(port.variable);
        }
        for (const auto& port : b.parameters) if (!parameters.count(port.variable))
            throw std::invalid_argument("unbound slice parameter");
    }
    std::set<Integer> expected;
    for (const auto& [id, port] : outputs) { (void)port; expected.insert(id); }
    if (available != expected) throw std::invalid_argument("dangling wires or missing graph outputs");
}
std::vector<Integer> SliceGraph::internal_variables() const {
    const auto external = indexed(boundary_.ports());
    std::set<Integer> internal;
    for (const auto& node : nodes_) for (const auto& p : node.slice.boundary().ports())
        if (!external.count(p.variable)) internal.insert(p.variable);
    return {internal.begin(), internal.end()};
}
namespace {
// Read only the open boundary; replacement does not need an owned, revalidated
// copy of every selected node merely to compare its ports.
SliceBoundary region_boundary(const SliceBoundary& outer,const SliceNodes& nodes,std::size_t begin,std::size_t count) {
    range_valid(begin,count,nodes.size());
    std::set<Integer> produced,consumed,parameters;
    for(std::size_t i=begin;i<begin+count;++i) {
        const auto& b=nodes[i].slice.boundary();
        for(const auto& p:b.inputs)consumed.insert(p.variable);
        for(const auto& p:b.outputs)produced.insert(p.variable);
        for(const auto& p:b.parameters)parameters.insert(p.variable);
    }
    SliceBoundary cut;
    for(std::size_t i=begin;i<begin+count;++i) {
        const auto& b=nodes[i].slice.boundary();
        for(const auto& p:b.inputs)if(!produced.contains(p.variable))cut.inputs.push_back(p);
        for(const auto& p:b.outputs)if(!consumed.contains(p.variable))cut.outputs.push_back(p);
    }
    for(const auto& p:outer.parameters)if(parameters.contains(p.variable))cut.parameters.push_back(p);
    return cut;
}
}
SliceGraph SliceGraph::region(std::size_t begin,std::size_t count)const {
    auto cut=region_boundary(boundary_,nodes_,begin,count);
    std::set<Integer> ids;
    for(std::size_t i=begin;i<begin+count;++i)ids.insert(nodes_[i].id);
    std::vector<SliceNode> selected;selected.reserve(count);
    for(std::size_t i=begin;i<begin+count;++i) {
        auto node=nodes_[i];std::erase_if(node.after,[&](const Integer& dep){return !ids.contains(dep);});
        selected.push_back(std::move(node));
    }
    return SliceGraph(std::move(cut),std::move(selected),context_);
}
SliceGraph SliceGraph::replaced(std::size_t begin,std::size_t count,CarrierSlice replacement)const {
    const auto cut=region_boundary(boundary_,nodes_,begin,count);
    if(!(cut==replacement.boundary()) || !(context_==replacement.context()))
        throw std::invalid_argument("replacement boundary/context mismatch");
    const Integer fresh=next_id_;
    std::set<Integer> selected,dependencies;
    std::vector<std::size_t> affected;
    for(std::size_t i=begin;i<begin+count;++i)selected.insert(nodes_[i].id);
    for(std::size_t i=begin;i<begin+count;++i) {
        for(const auto& dep:nodes_[i].after)if(!selected.contains(dep))dependencies.insert(dep);
        auto dependents=dependencies_->get(nodes_[i].id);
        if(count==1)affected=std::move(dependents);
        else affected.insert(affected.end(),std::lower_bound(dependents.begin(),dependents.end(),begin+count),dependents.end());
    }
    if(count>1) {std::sort(affected.begin(),affected.end());affected.erase(std::unique(affected.begin(),affected.end()),affected.end());}
    std::vector<std::pair<std::size_t,std::shared_ptr<const SliceNode>>> changes;
    changes.reserve(affected.size()+1);
    changes.emplace_back(begin,std::make_shared<const SliceNode>(SliceNode{fresh,std::move(replacement),{dependencies.begin(),dependencies.end()}}));
    for(auto i:affected) {
        auto node=nodes_[i];std::set<Integer> after;
        for(const auto& id:node.after)after.insert(selected.contains(id)?fresh:id);
        node.after.assign(after.begin(),after.end());
        changes.emplace_back(i,std::make_shared<const SliceNode>(std::move(node)));
    }
    auto index=std::make_shared<DependencyIndex>();
    index->begin=begin;index->removed=count-1;
    if(dependencies_->depth<31){index->parent=dependencies_;index->depth=dependencies_->depth+1;}
    else {
        dependencies_->materialize(index->entries);
        for(auto& [id,indices]:index->entries)index->translate(indices);
    }
    for(const auto& id:selected)index->entries[id]={};
    auto& dependents=index->entries[fresh];
    for(auto i:affected)dependents.push_back(i-(count-1));
    auto updated=[&] {
        if(count==1)return nodes_.updated(changes);
        // Payloads and untouched dependency lists remain shared. The directory
        // still gets compacted; a variable-sized persistent sequence is separate.
        std::vector<std::shared_ptr<const SliceNode>> handles;handles.reserve(nodes_.size()-count+1);
        std::size_t changed=0;
        for(std::size_t i=0;i<nodes_.size();++i)if(i<=begin || i>=begin+count) {
            if(changed<changes.size() && changes[changed].first==i)handles.push_back(changes[changed++].second);
            else handles.push_back(nodes_.handle(i));
        }
        return SliceNodes(std::move(handles));
    }();
    auto graph=SliceGraph(boundary_,std::move(updated),context_,false);
    graph.next_id_=fresh+1;graph.dependencies_=std::move(index);return graph;
}
} // namespace carrier

namespace carrier {
CarrierSlice CarrierSlice::boundary_phase(SliceBoundary b,BoundaryPhaseSlicePayload p,SliceContext c,Number scale,std::vector<QuantumOperation> residual,SliceOrigin origin) {
    b.validate();if(!b.parameters.empty())throw std::invalid_argument("boundary phase parameters");
    std::set<Integer> ids;for(const auto& port:b.ports())ids.insert(port.variable);
    for(const auto& [id,v]:p.unary)if(!ids.count(id))throw std::invalid_argument("boundary phase unary port");
    for(const auto& [pair,v]:p.binary)if(pair.first>=pair.second || !ids.count(pair.first) || !ids.count(pair.second))throw std::invalid_argument("boundary phase binary ports");
    return CarrierSlice(std::move(b),std::move(p),std::move(c),std::move(scale),std::move(residual),std::move(origin));
}
}
