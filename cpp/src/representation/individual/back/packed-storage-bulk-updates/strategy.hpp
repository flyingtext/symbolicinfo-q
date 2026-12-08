#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
namespace carrier::optimization {
class PackedPayload final : public StageAction<Semantic::individual,Engine::representation> {
    bool bytes_;
    std::vector<unsigned char> payload_,scratch_;
    Integer scalar_=0;
    static std::size_t checked_add(std::size_t a,std::size_t b) {
        if(b>std::numeric_limits<std::size_t>::max()-a) throw std::length_error("bit width overflow");
        return a+b;
    }
public:
    explicit PackedPayload(bool bytes=true):bytes_(bytes){}
    void append(const Integer& record,std::size_t shift) {
        if(!bytes_) {scalar_|=record<<shift;return;}
        const auto start=shift/8,offset=shift%8;
        scratch_.clear();boost::multiprecision::export_bits(record,std::back_inserter(scratch_),8,false);
        const auto required=checked_add(checked_add(start,scratch_.size()),offset?1:0);
        if(payload_.size()<required)payload_.resize(required,0);
        if(offset==0)std::copy(scratch_.begin(),scratch_.end(),payload_.begin()+start);
        else for(std::size_t i=0;i<scratch_.size();++i) {
            payload_[start+i]|=static_cast<unsigned char>(scratch_[i]<<offset);
            payload_[start+i+1]|=static_cast<unsigned char>(scratch_[i]>>(8-offset));
        }
    }
    Integer finish() const {
        if(!bytes_)return scalar_;
        Integer result=0;
        if(!payload_.empty())boost::multiprecision::import_bits(result,payload_.begin(),payload_.end(),8,false);
        return result;
    }
};
class PackedRecord final : public StageAction<Semantic::individual,Engine::representation> {
public:
    static Integer read(const Integer& payload,std::size_t width,std::size_t slot,std::size_t extent,
                        const std::vector<unsigned char>* bytes=nullptr) {
        if(slot>=extent)return 0;
        if(width && slot>std::numeric_limits<std::size_t>::max()/width)throw std::length_error("bit offset overflow");
        const auto shift=slot*width;
        const Integer mask=(Integer(1)<<width)-1;
        if(!bytes)return Integer((payload>>shift)&mask);
        const auto start=shift/8,offset=shift%8;
        if(width>std::numeric_limits<std::size_t>::max()-offset-7)throw std::length_error("bit width overflow");
        const auto length=(width+offset+7)/8;
        if(start>=bytes->size())return 0;
        const auto end=start+std::min(length,bytes->size()-start);
        Integer chunk;
        boost::multiprecision::import_bits(chunk,bytes->begin()+start,bytes->begin()+end,8,false);
        return Integer((chunk>>offset)&mask);
    }
};
class PackedUpdates final : public StageAction<Semantic::individual,Engine::representation> {
    bool bulk_;
public:
    explicit PackedUpdates(const Policy& policy):bulk_(policy.enabled("0018")){}
    template<class Values,class Items,class Update>
    Values execute(Values values,const Items& items,Update update) const {
        for(const auto& item:items) {
            if(bulk_) update(values,item);
            else {auto next=values;update(next,item);values=std::move(next);}
        }
        return values;
    }
};
class PackedIndex final : public StageAction<Semantic::individual,Engine::representation> {
public:
    using Bytes=std::vector<unsigned char>;
    static std::shared_ptr<const Bytes> get(const Integer& payload,std::once_flag& ready,
                                          std::shared_ptr<const Bytes>& cached,bool reuse=true) {
        if(!reuse) {
            auto bytes=std::make_shared<Bytes>();Integer remaining=payload;
            do {bytes->push_back(static_cast<unsigned char>((remaining&255).convert_to<unsigned>()));remaining>>=8;}while(remaining!=0);
            return bytes;
        }
        std::call_once(ready,[&] {
            auto bytes=std::make_shared<Bytes>();
            boost::multiprecision::export_bits(payload,std::back_inserter(*bytes),8,false);
            cached=std::move(bytes);
        });
        return cached;
    }
};
}
