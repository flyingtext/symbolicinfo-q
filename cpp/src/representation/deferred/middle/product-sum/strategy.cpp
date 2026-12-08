#include "representation/deferred/middle/product-sum/strategy.hpp"
#include "carrier/common/numeric/exact_complex.hpp"
namespace carrier {
bool ProductStateSum::merge_terms(std::vector<Term> terms,std::size_t max_terms,bool proportional) {

        std::vector<Term> out;
        for(auto& term:terms) {
            if(term.scale.is_zero()) continue;
            bool zero=false;
            for(const auto& pair:term.wires) if(pair[0].is_zero()&&pair[1].is_zero()) {zero=true;break;}
            if(zero) continue;
            auto it=std::find_if(out.begin(),out.end(),[&](const auto& other){return term.wires==other.wires;});
            if(it!=out.end()) {it->scale=it->scale+term.scale;continue;}
            // Compare projective directions using exact rational interpretations
            // of stored coefficients. Keep the representative's original wires;
            // no rounded division is used as a proof that two rays are equal.
            bool merged=false;
            if(proportional) for(auto& representative:out) {
                ExactComplex ratio{1,0};bool proportional=true;
                for(std::size_t q=0;q<term.wires.size();++q) {
                    if(term.wires[q]==representative.wires[q]) continue;
                    const auto a=ExactComplex::from(term.wires[q][0]),b=ExactComplex::from(term.wires[q][1]);
                    const auto c=ExactComplex::from(representative.wires[q][0]),d=ExactComplex::from(representative.wires[q][1]);
                    if(!a||!b||!c||!d || !((*a)*(*d)==(*b)*(*c))) {proportional=false;break;}
                    ratio=ratio*(c->zero()?(*b)/(*d):(*a)/(*c));
                }
                if(!proportional) continue;
                const auto a=ExactComplex::from(representative.scale),b=ExactComplex::from(term.scale);
                if(!a||!b) continue;
                representative.scale=((*a)+ratio*(*b)).number();merged=true;break;
            }
            if(!merged) out.push_back(std::move(term));
        }
        std::erase_if(out,[](const auto& term){return term.scale.is_zero();});
        terms_=std::move(out);
        return terms_.size()<=max_terms;
    }
}
namespace carrier::optimization {
bool MergeProportionalProducts::execute(ProductMergeRequest r) const {return r.result.merge_terms(std::move(r.terms),r.max_terms,true);}
bool MergeIdenticalProducts::execute(ProductMergeRequest r) const {return r.result.merge_terms(std::move(r.terms),r.max_terms,false);}
}
