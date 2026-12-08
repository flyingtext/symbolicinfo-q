#include "contraction/individual/middle/causal-output-peeling/strategy.hpp"
namespace carrier {
QueryPeeler::QueryPeeler(const QuantumCircuit& source,optimization::Policy policy):optimizations_(policy),prefix_(source) {
 if(has_controlled(source.operations()))return;
 optimization::output_peeling(policy).execute({*this,source});
}
}
