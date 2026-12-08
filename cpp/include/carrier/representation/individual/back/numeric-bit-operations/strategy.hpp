#pragma once
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <limits>
namespace carrier::optimization {
class NumericBitOperations final : public StageAction<Semantic::individual,Engine::representation> {
    bool direct_;
public:
    explicit NumericBitOperations(bool direct):direct_(direct){}
    explicit NumericBitOperations(const Policy& policy):direct_(policy.enabled("0024")){}
    bool test(const Integer& key,std::size_t position) const {
        if(direct_ && key>=0 && position<=std::numeric_limits<unsigned>::max())
            return boost::multiprecision::bit_test(key,static_cast<unsigned>(position));
        return (key & (Integer(1)<<position))!=0;
    }
    void unset(Integer& key,std::size_t position) const {
        if(direct_ && key>=0 && position<=std::numeric_limits<unsigned>::max())
            boost::multiprecision::bit_unset(key,static_cast<unsigned>(position));
        else key&=~(Integer(1)<<position);
    }
    void set(Integer& key,std::size_t position) const {
        if(direct_ && key>=0 && position<=std::numeric_limits<unsigned>::max())
            boost::multiprecision::bit_set(key,static_cast<unsigned>(position));
        else key|=Integer(1)<<position;
    }
};
}
