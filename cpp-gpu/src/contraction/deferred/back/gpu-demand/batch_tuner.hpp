#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>
namespace carrier::optimization {
// Bounded online search. Each candidate gets an unmeasured warm-up followed
// by two completed batches. A plateau restores the best smaller batch.
class GpuBatchTuner final {
    std::size_t capacity_,batch_,best_=0;
    unsigned samples_=0;
    double elapsed_=0,best_rate_=0;
    bool probing_;
public:
    static bool adaptive(const char* setting) {
        if(!setting || std::string_view(setting)=="adaptive")return true;
        if(std::string_view(setting)=="maximum")return false;
        throw std::invalid_argument("CARRIER_GPU_BATCH_MODE must be adaptive or maximum");
    }
    GpuBatchTuner(std::size_t capacity,std::size_t initial,bool adaptive=true)
        :capacity_(capacity),batch_(adaptive?std::min(capacity,std::max(std::size_t(1),initial)):capacity),probing_(adaptive && batch_<capacity) {
        if(!capacity)throw std::invalid_argument("GPU batch capacity must be positive");
    }
    std::size_t batch()const{return batch_;}
    bool probing()const{return probing_;}
    double best_rate()const{return best_rate_;}
    bool observe(std::size_t completed,double seconds) {
        if(!probing_ || completed!=batch_ || !std::isfinite(seconds) || seconds<=0)return false;
        if(samples_++==0)return false;
        elapsed_+=seconds;if(samples_<3)return false;
        const auto rate=2*double(batch_)/elapsed_;
        if(!best_ || rate>best_rate_*1.10) {best_=batch_;best_rate_=rate;}
        else {batch_=best_;probing_=false;return true;}
        if(batch_==capacity_){probing_=false;return true;}
        batch_=std::min(capacity_,batch_>capacity_/2?capacity_:batch_*2);
        samples_=0;elapsed_=0;return true;
    }
};
}
