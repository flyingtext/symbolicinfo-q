#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/common/circuit/registry.hpp"
namespace carrier {
std::shared_ptr<DiagonalMixerKernel> compile_slice_execution(const QuantumCircuit& circuit,std::size_t extra_bytes,bool point_queries,optimization::Policy policy){return circuit::Registry::execution(compile_slice_program(circuit,policy),extra_bytes,point_queries);}
}
