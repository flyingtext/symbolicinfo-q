#include "contraction/deferred/back/matrix-tile/strategy.hpp"
namespace carrier {
std::vector<Number> local_matrix_product(std::span<const Number> a,std::span<const Number> b,std::size_t n,optimization::Policy policy) {
 if(n==0 || n>256 || a.size()!=n*n || b.size()!=n*n)throw std::invalid_argument("invalid local matrix product dimensions");
 return optimization::matrix_product(policy).execute({a,b,n});
}
}
