#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
namespace carrier::optimization {
namespace {
constexpr std::string_view registered[]={
    "0000","0001","0002","0003","0004","0005","0006","0007","0008","0009","0010","0011",
    "0012","0013","0014","0015","0016","0017","0018","0019","0020","0021","0022","0023",
    "0024","0025","0026","0027","0028","0029","0030","0031","0032","0033","0034","0035",
    "0036","0037","0038","0039","0040","0041","0042","0043","0044","0045","0046","0047",
    "0048","0049","0050","0051","0052","0053","0054","0055","0057","0058","0059","0060",
    "0061","0062","0063","0064","0065","0066","0067","0068","0069","0070","0072","0073",
    "0074","0075","0076","0077","0078","0079","0080","0081","0082","0083","0084","0085",
    "0086","0087","0088","0089","0090","0091","0092","0093","0094","0095","0096","0097",
    "0098","0099","0100","0101","0102","0103","0104","0105","0106","0107","0108","0109",
    "0110","0111","0112","0113","0114","0115","0116","0117","0118","0119","0120","0121",
    "0122","0123","0124","0125","0126","0127","0128","0129","0130","0131","0132","0133",
    "0134","0135","0136","0137","0140","0141","0142","0143","0144","0145","0146","0147",
    "0148","0150","0151","0152","0153","0154","0155","0156","0157","0158","0159","0160",
    "0161","0162","0163","0164","0165","0166","0167","0168","0169","0171","0172","0173",
    "0174","0175","0176","0177","0178","0179","0180","0181","0182","0183","0184","0185","0186","0187",
};
}

std::span<const std::string_view> Policy::integrated_ids() noexcept { return registered; }
bool Policy::integrated(std::string_view id) noexcept {
    static constexpr auto available=[] {
        std::array<bool,192> result{};
        for(auto name:registered) {
            unsigned index=0;for(char digit:name)index=index*10+unsigned(digit-'0');
            result[index]=true;
        }
        return result;
    }();
    if(id.size()!=4)return false;
    unsigned value=0;
    for(char digit:id){if(digit<'0'||digit>'9')return false;value=value*10+unsigned(digit-'0');}
    return value<available.size() && available[value];
}
unsigned Policy::index(std::string_view id) {
    if(!integrated(id)) throw std::invalid_argument("optimization unavailable in this backend or not yet modularized");
    unsigned result=0;for(char digit:id) result=result*10+unsigned(digit-'0');return result;
}
Policy Policy::with(std::string_view id,bool enabled) const {
    const auto i=index(id);auto result=*this;result.explicit_.set(i);result.values_.set(i,enabled);return result;
}
Policy Policy::with_defaults(const Policy& defaults) const {
    auto result=*this;
    result.values_=(values_ & explicit_) | (defaults.values_ & ~explicit_);
    result.explicit_|=defaults.explicit_;
    return result;
}
Policy::Choice Policy::choice(std::string_view id) const {
    const auto i=index(id);return !explicit_[i]?Choice::inherit:values_[i]?Choice::on:Choice::off;
}
bool Policy::enabled(std::string_view id,bool inherited) const {
    const auto value=choice(id);return value==Choice::inherit?inherited:value==Choice::on;
}
}
