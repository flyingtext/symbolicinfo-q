#pragma once
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <algorithm>
#include <numeric>
namespace optimization {
using carrier::Integer;
using carrier::Real;
// A bit swaps two disjoint tour positions. Each edge depends on at most
// two bits; its exact Walsh expansion needs at most four local evaluations.
struct SwapCost {
    std::vector<std::pair<std::size_t,std::size_t>> pairs;
    std::map<Integer,Real> energies;
    template<class Distance>
    SwapCost(const std::vector<std::size_t>& tour, std::vector<std::pair<std::size_t,std::size_t>> swaps, Distance distance)
        : pairs(std::move(swaps)) {
        const auto n=tour.size();
        std::vector<std::size_t> owner(n,pairs.size()), partner(n);
        std::iota(partner.begin(),partner.end(),std::size_t(0));
        for(std::size_t q=0;q<pairs.size();++q) {
            auto [a,b]=pairs[q];
            if(a==0 || b==0 || a>=n || b>=n || a==b || owner[a]!=pairs.size() || owner[b]!=pairs.size())
                throw std::invalid_argument("swap positions must be disjoint and exclude city zero");
            owner[a]=owner[b]=q;partner[a]=b;partner[b]=a;
        }
        for(std::size_t a=0;a<n;++a) {
            const auto b=(a+1)%n;
            std::vector<std::size_t> bits;
            for(auto pos:{a,b})if(owner[pos]!=pairs.size() && std::find(bits.begin(),bits.end(),owner[pos])==bits.end())bits.push_back(owner[pos]);
            const auto count=std::size_t(1)<<bits.size();
            for(std::size_t mask=0;mask<count;++mask) {
                Integer global=0;Real coefficient=0;
                for(std::size_t j=0;j<bits.size();++j)if(mask&(std::size_t(1)<<j))global|=Integer(1)<<bits[j];
                for(std::size_t key=0;key<count;++key) {
                    auto city=[&](std::size_t pos) {
                        for(std::size_t j=0;j<bits.size();++j)if(owner[pos]==bits[j] && (key&(std::size_t(1)<<j)))return tour[partner[pos]];
                        return tour[pos];
                    };
                    unsigned parity=0;for(auto v=mask&key;v;v>>=1)parity^=unsigned(v&1);
                    coefficient+=(parity?-Real(1):Real(1))*distance(city(a),city(b));
                }
                energies[global]+=coefficient/Real(count);
            }
        }
        for(auto it=energies.begin();it!=energies.end();)if(it->second==0)it=energies.erase(it);else ++it;
    }
    void apply(std::vector<std::size_t>& tour,const Integer& key) const {
        for(std::size_t q=0;q<pairs.size();++q)if((key&(Integer(1)<<q))!=0)std::swap(tour[pairs[q].first],tour[pairs[q].second]);
    }
    std::vector<std::size_t> decode(std::vector<std::size_t> tour,const Integer& key) const {
        apply(tour,key);return tour;
    }
};
}
