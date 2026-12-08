#include "carrier/representation/deferred/front/circuit_slice_front.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "carrier/representation/deferred/front/local_region_recognition.hpp"
#include "carrier/common/execution/ordered_trials.hpp"
#include <set>
namespace carrier {
CircuitSliceProgram CircuitSliceFront::prepare(const QuantumCircuit& circuit, optimization::Policy policy, Integer revision) {
    if (revision < 0) throw std::invalid_argument("negative circuit revision");
    const auto width = detail::index(circuit.qubits());
    const auto whole=circuit::Registry::recognize(circuit.operations(),circuit.qubits(),policy,nullptr);
    const bool registered=whole && !whole->family.empty() && whole->consumed==circuit.operations().size();
    SliceContext context{policy};
    SliceBoundary outer;
    std::vector<Integer> current(width);
    Integer next = 0;
    for (std::size_t q=0;q<width;++q) { current[q]=next++; outer.inputs.push_back({current[q],Integer(q)}); }
    std::vector<SliceNode> nodes;
    std::vector<bool> used(width,false);
    std::vector<std::optional<Integer>> writers(width);
    std::optional<Integer> previous_layer;
    std::set<Integer> layer_fence;

    auto append = [&](std::vector<Integer> physical, std::vector<QuantumOperation> ops, SliceOrigin origin) {
        SliceBoundary b;
        for (const auto& q:physical) {
            const auto i=detail::index(q);
            b.inputs.push_back({current[i],q}); current[i]=next++;
            b.outputs.push_back({current[i],q}); used[i]=true;
        }
        // Explicit layers remain barriers. Within a layer, only actual wire
        // producers constrain a slice; full-support filters join all wires.
        if(origin.layer!=previous_layer) {
            layer_fence.clear();
            for(const auto& writer:writers)if(writer)layer_fence.insert(*writer);
            previous_layer=origin.layer;
        }
        auto dependencies=layer_fence;
        for(const auto& q:physical)if(writers[detail::index(q)])dependencies.insert(*writers[detail::index(q)]);
        const Integer id=nodes.size();
        for(const auto& q:physical)writers[detail::index(q)]=id;
        nodes.push_back({id,CarrierSlice::operations(std::move(b),std::move(ops),context,1,{},std::move(origin)),
            std::vector<Integer>(dependencies.begin(),dependencies.end())});
    };
    struct Prepared {std::vector<Integer> physical;std::vector<QuantumOperation> operations;SliceOrigin origin;};
    std::vector<std::pair<std::size_t,std::size_t>> layers;
    for(std::size_t begin=0;begin<circuit.operations().size();) {
        const auto it=std::upper_bound(circuit.layer_ends().begin(),circuit.layer_ends().end(),begin);
        const auto end=it==circuit.layer_ends().end()?circuit.operations().size():*it;
        layers.emplace_back(begin,end);begin=end;
    }
    // Analyze immutable layers concurrently; ordered assembly owns wire IDs.
    ordered_trials(layers.size(),compile_parallel_width(policy,circuit.operations().size()>=64),policy,[&](std::size_t layer) {
        const auto [layer_begin,end]=layers[layer];
        std::vector<Prepared> prepared;
        std::span<const QuantumOperation> pending(circuit.operations().data()+layer_begin,end-layer_begin);
        std::vector<QuantumOperation> compacted;
        std::vector<std::size_t> origins;for(auto i=layer_begin;i<end;++i)origins.push_back(i);
        std::size_t origin_offset=0;
        while(!pending.empty()) {
            std::size_t scanned=0;
            auto candidate=registered?std::optional<circuit::Candidate>(circuit::Candidate{pending.size(),whole->wires,{},whole->family}):
                circuit::Registry::recognize(pending,circuit.qubits(),policy,&scanned);
            std::vector<std::size_t> selected;
            if(candidate) {
                selected=candidate->selected;
                if(selected.empty())for(std::size_t j=0;j<candidate->consumed;++j)selected.push_back(j);
            } else selected.push_back(0);
            if(selected.empty() || selected.front()!=0 || selected.back()>=pending.size() ||
                !std::is_sorted(selected.begin(),selected.end()) || std::adjacent_find(selected.begin(),selected.end())!=selected.end())
                throw std::logic_error("invalid circuit candidate selection");
            std::vector<Integer> physical;
            if(candidate)physical=candidate->wires;
            else if(const auto support=operation_support(pending[0]))physical=*support;
            else for(std::size_t q=0;q<width;++q)physical.emplace_back(q);
            std::map<Integer,Integer> local;for(std::size_t i=0;i<physical.size();++i)local.emplace(physical[i],Integer(i));
            bool identity=physical.size()==width;for(std::size_t i=0;i<physical.size();++i)identity=identity && physical[i]==Integer(i);
            auto mask=[&](const Integer& m){if(identity)return Integer(m);Integer result=0;for(std::size_t i=0;i<physical.size();++i)if((m&(Integer(1)<<detail::index(physical[i])))!=0)result|=Integer(1)<<i;return result;};
            SliceOrigin origin{revision,{},Integer(std::upper_bound(circuit.layer_ends().begin(),circuit.layer_ends().end(),layer_begin)-circuit.layer_ends().begin())};std::vector<QuantumOperation> ops;
            if(candidate)origin.family=candidate->family;
            for(const auto j:selected) {
                const auto& op=pending[j];origin.operations.emplace_back(origins[origin_offset+j]);
                if(const auto* gate=std::get_if<Gate>(&op)) {
                    std::vector<Integer> targets;for(const auto& q:gate->targets())targets.push_back(local.at(q));
                    ops.emplace_back(gate->remapped(std::move(targets)));
                } else if(const auto* c=std::get_if<ControlledGate>(&op)) {
                    std::vector<Integer> controls,targets;
                    for(const auto& q:c->controls())controls.push_back(local.at(q));
                    for(const auto& q:c->kernel().targets())targets.push_back(local.at(q));
                    ops.emplace_back(ControlledGate(std::move(controls),c->kernel().remapped(std::move(targets)),c->pattern()));
                } else if(!std::holds_alternative<QuantumFilter>(op)) {
                    if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
                        PhasePolynomial mapped;for(const auto& [m,v]:phase->angles)mapped.angles[mask(m)]=v;
                        for(const auto& [m,v]:phase->exact_angles)mapped.exact_angles[mask(m)]=v;ops.emplace_back(std::move(mapped));
                    } else {
                        WalshDiagonal mapped;for(const auto& [m,v]:std::get<WalshDiagonal>(op).coefficients)mapped.coefficients[mask(m)]=v;ops.emplace_back(std::move(mapped));
                    }
                } else ops.push_back(op);
            }
            prepared.push_back({std::move(physical),std::move(ops),std::move(origin)});
            if(selected.back()+1==selected.size()) {
                pending=pending.subspan(selected.size());
                origin_offset+=selected.size();
            } else {
                // Materialize only a genuinely scattered selection; compact once.
                std::vector<QuantumOperation> remaining;
                std::vector<std::size_t> remaining_origins;
                remaining.reserve(pending.size()-selected.size());
                remaining_origins.reserve(remaining.capacity());
                std::size_t chosen=0;
                for(std::size_t j=0;j<pending.size();++j) {
                    if(chosen<selected.size() && selected[chosen]==j){++chosen;continue;}
                    remaining.push_back(pending[j]);remaining_origins.push_back(origins[origin_offset+j]);
                }
                compacted=std::move(remaining);pending=compacted;
                origins=std::move(remaining_origins);origin_offset=0;
            }
        }
        return prepared;
    },[&](std::size_t,auto take){
        for(auto& part:take())append(std::move(part.physical),std::move(part.operations),std::move(part.origin));
        return false;
    });
    // Explicit identity connects untouched inputs to distinct output variables.
    std::vector<Integer> idle;
    for(std::size_t q=0;q<width;++q)if(!used[q])idle.emplace_back(q);
    if(!idle.empty())append(std::move(idle),{},SliceOrigin{revision,{}});
    for(std::size_t q=0;q<width;++q)outer.outputs.push_back({current[q],Integer(q)});
    return {circuit,SliceGraph(std::move(outer),std::move(nodes),context)};
}
}
