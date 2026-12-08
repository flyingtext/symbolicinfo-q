#include "carrier/contraction/deferred/middle/survey_optimization.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
namespace carrier::optimization {
std::optional<CarrierSlice> ExactLocalTemplates::execute(const CarrierSlice& source,SurveyWork& work) {
    const auto* ops=std::get_if<OperationSlicePayload>(&source.payload());
    const auto width=source.boundary().inputs.size();
    if(!ops || ops->operations.size()<3 || ops->operations.size()>32 || width==0 || width>2 || !source.residual().empty())return {};
    // Restrict the first catalogue to exact monomial Clifford gates. No angle
    // tolerance, projective equality or floating-point H*H matching is used.
    for(const auto& op:ops->operations){const auto* g=std::get_if<Gate>(&op);if(!g || !g->monomial())return {};}
    const auto policy=source.context().policy;const auto n=std::size_t(1)<<width;
    if(!work.spend(ops->operations.size()*n*n*n))return {};
    const auto target=local_slice_matrix(CarrierSlice::operations(source.boundary(),ops->operations,source.context()),n*n);
    std::vector<std::vector<QuantumOperation>> words(1);
    for(std::size_t q=0;q<width;++q) {
        words.push_back({Gate::x(Integer(q),policy)});words.push_back({Gate::y(Integer(q),policy)});words.push_back({Gate::z(Integer(q),policy)});
        words.push_back({Gate({Integer(q)},{1,0,0,Number(Complex{0,1})},policy)});
        words.push_back({Gate({Integer(q)},{1,0,0,Number(Complex{0,-1})},policy)});
    }
    if(width==2) {
        words.push_back({Gate::cx(0,1,policy)});words.push_back({Gate::cx(1,0,policy)});words.push_back({Gate::swap(0,1,policy)});
        words.push_back({Gate({0,1},{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,-1},policy)});
    }
    using Matrix=std::vector<Number>;std::vector<Matrix> matrices;
    for(const auto& word:words) {
        if(!work.spend(n*n*n))return {};
        matrices.push_back(local_slice_matrix(CarrierSlice::operations(source.boundary(),word,source.context()),n*n));
    }
    std::optional<CarrierSlice> best;Integer cost=local_slice_cost(source);
    // Meet in the middle: U = B A iff U A^dagger = B. Keep exact global phase.
    for(std::size_t a=0;a<words.size();++a) {
        if(!work.spend(n*n*n+words.size()*n*n))break;
        Matrix needed(n*n);
        for(std::size_t r=0;r<n;++r)for(std::size_t c=0;c<n;++c)for(std::size_t k=0;k<n;++k)
            needed[r*n+c]=needed[r*n+c]+target[r*n+k]*conjugate(matrices[a][c*n+k]);
        for(std::size_t b=0;b<words.size();++b)if(needed==matrices[b]) {
            auto word=words[a];word.insert(word.end(),words[b].begin(),words[b].end());
            auto candidate=CarrierSlice::operations(source.boundary(),std::move(word),source.context(),source.scale(),{},source.origin());
            const auto value=local_slice_cost(candidate);if(value<cost){cost=value;best=std::move(candidate);}
        }
    }
    return best;
}
}
