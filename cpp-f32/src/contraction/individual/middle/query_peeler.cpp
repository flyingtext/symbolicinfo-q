#include "contraction/individual/middle/causal-output-peeling/strategy.hpp"
namespace carrier {
QueryPeeler::QueryPeeler(const QuantumCircuit& source,optimization::Policy policy):optimizations_(policy),prefix_(source.with_matrix_sharing(policy.enabled("0162",source.matrix_sharing()))) {
 if(!has_controlled(source.operations()))optimization::output_peeling(policy).execute({*this,source});
}
}
