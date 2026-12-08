#include "carrier/contraction/individual/back/reverse_suffix_cache.hpp"
#include "contraction/individual/back/reverse-suffix-cache/strategy.hpp"
namespace carrier {
ReverseSuffixCache::ReverseSuffixCache(QuantumCircuit source,std::size_t max_wires,std::size_t max_operations,std::size_t max_cells,optimization::Policy policy)
 :source_(source.with_matrix_sharing(policy.enabled("0162",source.matrix_sharing()))),start_(source_.operations().size()),max_cells_(max_cells) {
 if(!has_controlled(source_.operations()))optimization::reverse_suffix(policy).execute({*this,max_wires,max_operations});
}
}
