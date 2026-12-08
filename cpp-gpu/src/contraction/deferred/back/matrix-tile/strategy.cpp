#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/deferred/back/matrix-tile/strategy.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
namespace {
template<std::size_t Size> std::vector<Number> product(std::span<const Number> a,std::span<const Number> b,std::size_t size,const Policy& policy) {
    const NumberProduct multiply(policy);
    const auto n=Size?Size:size;
    std::vector<Number> out(n*n);
    constexpr std::size_t tile=4;
    const auto tiles=(n+tile-1)/tile;
    Parallel::for_each(tiles*tiles,n>=16?1:tiles*tiles,[&](std::size_t index) {
        const auto row=index/tiles*tile,column=index%tiles*tile;
        for(std::size_t k=0;k<n;++k)
            for(std::size_t r=row;r<std::min(n,row+tile);++r)
                for(std::size_t c=column;c<std::min(n,column+tile);++c)
                    out[r*n+c]=out[r*n+c]+multiply(a[r*n+k],b[k*n+c]);
    },policy);
    return out;
}
}
std::vector<Number> TiledMatrixProduct::execute(MatrixProductRequest r) const {
 const auto [a,b,n,policy]=r;
 if(n==2)return product<2>(a,b,n,policy);
 if(n==4)return product<4>(a,b,n,policy);
 return product<0>(a,b,n,policy);
}
std::vector<Number> SerialMatrixProduct::execute(MatrixProductRequest r) const {
 const auto [a,b,n,policy]=r;std::vector<Number> out(n*n);
 const NumberProduct multiply(policy);
 for(std::size_t row=0;row<n;++row)for(std::size_t column=0;column<n;++column)
  for(std::size_t k=0;k<n;++k)out[row*n+column]=out[row*n+column]+multiply(a[row*n+k],b[k*n+column]);
 return out;
}
}
