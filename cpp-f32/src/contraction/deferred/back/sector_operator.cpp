#include "carrier/contraction/deferred/back/sector_operator.hpp"
#include <bit>
namespace carrier {
Factor sector_operator(const CarrierSlice& s,bool number,std::size_t cells) {
    const auto width=s.boundary().inputs.size();if(width>6)throw std::length_error("sector boundary width");
    const auto n=std::size_t(1)<<width;std::vector<std::vector<std::size_t>> blocks(number?width+1:2);
    for(std::size_t x=0;x<n;++x)blocks[number?std::popcount(x):std::popcount(x)%2].push_back(x);
    std::size_t needed=0;for(const auto& block:blocks)needed+=block.size()*block.size();if(needed>cells)throw std::length_error("sector cell budget");
    Factor result;for(const auto& p:s.boundary().inputs)result.variables.push_back(p.variable);for(const auto& p:s.boundary().outputs)result.variables.push_back(p.variable);
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    for(const auto& block:blocks) {
        const auto d=block.size();std::vector<std::size_t> index(n,n);for(std::size_t i=0;i<d;++i)index[block[i]]=i;
        std::vector<Number> matrix(d*d);for(std::size_t i=0;i<d;++i)matrix[i*d+i]=1;
        for(const auto& op:ops) {
            const auto& g=std::get<Gate>(op);const auto local=std::size_t(1)<<g.targets().size();std::vector<Number> next(d*d);
            for(std::size_t i=0;i<d;++i) {
                const auto x=block[i];auto base=x;std::size_t col=0;
                for(std::size_t q=0;q<g.targets().size();++q){const auto bit=detail::index(g.targets()[q]);col|=((x>>bit)&1)<<q;base&=~(std::size_t(1)<<bit);}
                for(std::size_t row=0;row<local;++row) {
                    const auto& value=g.matrix()[row*local+col];if(value==Number(0))continue;
                    auto y=base;for(std::size_t q=0;q<g.targets().size();++q)y|=((row>>q)&1)<<detail::index(g.targets()[q]);
                    if(y>=n || index[y]==n)throw std::invalid_argument("gate violates conserved sector");
                    for(std::size_t c=0;c<d;++c)next[index[y]*d+c]=next[index[y]*d+c]+value*matrix[i*d+c];
                }
            }
            matrix=std::move(next);
        }
        for(std::size_t y=0;y<d;++y)for(std::size_t x=0;x<d;++x)if(!(matrix[y*d+x]==Number(0)))result.entries.emplace(Integer(block[x]+n*block[y]),matrix[y*d+x]);
    }
    return result;
}
}
