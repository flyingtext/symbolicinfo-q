#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier {
struct CircuitSliceProgram;
// A sparse tensor: assignment bit i is the Boolean variable variables[i].
struct Factor {
    std::vector<Integer> variables;
    std::map<Integer, Number> entries;
    std::optional<std::map<Integer, Number>> spectrum = {};
};
struct GatherSite {
    std::size_t factor;std::vector<Integer> input,output;Integer wire;
    std::vector<Integer> next;std::vector<Number> weights;
};
class FactorGraph final {
public:
    explicit FactorGraph(optimization::Policy policy={}) : optimizations_(policy) {}
    static FactorGraph from_factors(std::vector<Factor> factors, std::vector<Integer> outputs = {}, optimization::Policy policy = {}) {
        FactorGraph result(policy);
        result.factors_=std::move(factors); result.outputs_=std::move(outputs);
        if(!result.outputs_.empty()) {
            for(const auto& v:result.outputs_) if(v>=result.next_variable_) result.next_variable_=v+1;
            for(const auto& f:result.factors_) for(const auto& v:f.variables)
                if(v>=result.next_variable_) result.next_variable_=v+1;
        }
        return result;
    }
    static FactorGraph ket_open(const QuantumCircuit& circuit,optimization::Policy policy={});
    static FactorGraph ket_front(const QuantumCircuit& circuit,optimization::Policy policy);
    static FactorGraph ket(const QuantumCircuit& circuit, const Integer& key,optimization::Policy policy={});
    static FactorGraph born(const QuantumCircuit& circuit, const std::vector<Predicate>& conditions = {},optimization::Policy policy={});
    static FactorGraph born_open(const QuantumCircuit&, const std::vector<Predicate>& conditions = {},optimization::Policy policy={});
    FactorGraph observations(const std::vector<Predicate>& conditions) const;
    const std::vector<Integer>& outputs() const { return outputs_; }
    const std::vector<GatherSite>& gathers() const { return gathers_; }
    const std::vector<Factor>& factors() const { return factors_; }
private:
    optimization::Policy optimizations_;
    friend class KetLowering;
    friend class LayerPlan;
    std::vector<std::vector<std::size_t>> layers_;
    std::map<Integer,std::size_t> layer_clock_;
    std::optional<std::size_t> forced_layer_;
    void record_layer(std::size_t begin,const std::vector<Integer>& targets);
    void matrix(const std::vector<Integer>& targets,const std::vector<Number>& values,
                std::vector<Integer>& wires,bool conjugated=false);
    std::vector<GatherSite> gathers_;
    std::vector<Integer> outputs_;
    static FactorGraph born_impl(const QuantumCircuit&, const std::vector<Predicate>&, bool open,optimization::Policy);
    Integer next_variable_ = 0;
    std::vector<Factor> factors_;
    Integer variable() { return next_variable_++; }
    std::vector<Integer> branch(const CircuitSliceProgram&, bool conjugated);
    void predicate(const Predicate&, const std::vector<Integer>& wires);
    void diagonal(const std::map<Integer,Number>& coefficients,const std::vector<Integer>& wires,bool conjugated);
};
} // namespace carrier
