#include "carrier/representation/deferred/middle/product_update.hpp"
namespace carrier {
std::optional<ProductUpdatePattern> product_update_pattern(std::span<const QuantumOperation> ops) {
    if(ops.size()<3 || ops.size()%2==0 || ops.size()>4096)return {};
    const auto middle=ops.size()/2;const auto* center=std::get_if<Gate>(&ops[middle]);
    if(!center || !center->diagonal() || center->targets().empty())return {};
    const auto dim=center->matrix().size()/(std::size_t(1)<<center->targets().size());
    // A constant diagonal with one exceptional assignment is aI+b|k><k|.
    Number common=center->matrix()[0];
    if(dim>2 && !(center->matrix()[dim+1]==common) && center->matrix()[2*(dim+1)]==center->matrix()[dim+1])common=center->matrix()[dim+1];
    std::optional<std::size_t> special;
    for(std::size_t k=0;k<dim;++k)if(!(center->matrix()[k*(dim+1)]==common)){if(special)return {};special=k;}
    if(!special)return {};
    for(std::size_t i=0;i<middle;++i) {
        const auto* a=std::get_if<Gate>(&ops[i]);const auto* b=std::get_if<Gate>(&ops[ops.size()-1-i]);
        if(!a || !b || (a->targets().size()!=1 && structure::clifford(*a)!=structure::Clifford::swap) || !structure::inverse_pair(*a,*b))return {};
    }
    return ProductUpdatePattern{common,center->matrix()[*special*(dim+1)]-common,*special};
}
std::optional<ProductUpdate> product_update(std::span<const QuantumOperation> ops,std::size_t width) {
    const auto pattern=product_update_pattern(ops);if(!pattern)return {};
    const auto middle=ops.size()/2;const auto& center=std::get<Gate>(ops[middle]);
    std::vector<structure::Matrix2> basis(width,structure::Matrix2{1,0,0,1});
    std::vector<std::size_t> labels(width);for(std::size_t q=0;q<width;++q)labels[q]=q;
    for(std::size_t i=0;i<middle;++i) {
        const auto* a=std::get_if<Gate>(&ops[i]);const auto* b=std::get_if<Gate>(&ops[ops.size()-1-i]);
        if(!a || !b || !structure::inverse_pair(*a,*b))return {};
        if(structure::clifford(*a)==structure::Clifford::swap)std::swap(labels.at(detail::index(a->targets()[0])),labels.at(detail::index(a->targets()[1])));
        else if(a->targets().size()==1) {
            const auto q=labels.at(detail::index(a->targets()[0]));const auto& m=a->matrix();
            basis[q]=structure::multiply({m[0],m[1],m[2],m[3]},basis[q]);
        } else return {};
    }
    ProductUpdate result{pattern->identity,pattern->product,std::vector<structure::Matrix2>(width,structure::Matrix2{1,0,0,1})};
    for(std::size_t i=0;i<center.targets().size();++i) {
        const auto q=labels.at(detail::index(center.targets()[i]));const auto row=(pattern->assignment>>i)&1;const auto& m=basis[q];
        for(std::size_t y=0;y<2;++y)for(std::size_t x=0;x<2;++x)result.factors[q][2*y+x]=conjugate(m[2*row+y])*m[2*row+x];
    }
    return result;
}
}
