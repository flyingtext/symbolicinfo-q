#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <algorithm>
#include <array>
#include <span>
#include <vector>
namespace carrier::optimization {
struct ProductTableInput {std::span<const std::array<Complex,2>> input;Policy policy;};
using ProductTableStrategy=Strategy<Semantic::individual,Engine::contraction,ProductTableInput,std::vector<Complex>>;
inline Complex product_table_multiply(const Complex& a,const Complex& b) {
    return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};
}
class DirectProductBoundary final : public ProductTableStrategy {
public:
    std::vector<Complex> execute(ProductTableInput request) const override {
        auto input=request.input;
        std::vector<Complex> state(std::size_t(1)<<input.size());
        Parallel::for_each_cooperative(state.size(),16,[&](std::size_t key) {
            Complex value{1,0};
            for(std::size_t q=0;q<input.size();++q) value=product_table_multiply(value,input[q][(key>>q)&1]);
            state[key]=std::move(value);
        },request.policy);
        return state;
    }
};
class TabledProductBoundary final : public ProductTableStrategy {
public:
    std::vector<Complex> execute(ProductTableInput request) const override {
        auto input=request.input;
        std::vector<Complex> state(std::size_t(1)<<input.size());
        const auto low_width=std::min<std::size_t>(input.size(),8);
        const auto low_size=std::size_t(1)<<low_width;
        std::vector<Complex> low(low_size);
        for(std::size_t key=0;key<low_size;++key) {
            Complex a{1,0};
            for(std::size_t q=0;q<low_width;++q) a=product_table_multiply(a,input[q][(key>>q)&1]);
            low[key]=std::move(a);
        }
        Parallel::for_each_cooperative(state.size()/low_size,16,[&](std::size_t block) {
            Complex high{1,0};
            for(std::size_t q=low_width;q<input.size();++q) high=product_table_multiply(high,input[q][(block>>(q-low_width))&1]);
            for(std::size_t key=0;key<low_size;++key) state[block*low_size+key]=product_table_multiply(low[key],high);
        },request.policy);
        return state;
    }
};
class ProductBoundary {
 const ProductTableStrategy& strategy_;Policy policy_;
public:
 ProductBoundary(const ProductTableStrategy& strategy,Policy policy):strategy_(strategy),policy_(std::move(policy)){}
 std::vector<Complex> execute(std::span<const std::array<Complex,2>> input) const{return strategy_.execute({input,policy_});}
};
inline ProductBoundary product_boundary(const Policy& policy) {
 static const TabledProductBoundary optimized;static const DirectProductBoundary reference;
 return {policy.enabled("0144")?static_cast<const ProductTableStrategy&>(optimized):reference,policy};
}
}
