#pragma once
#include "carrier/common/numeric/number.hpp"
#include <cstdint>
namespace carrier::detail {
// Payload ownership only; allocator headers and mutable query caches are excluded.
inline std::size_t integer_heap_bytes(const Integer& value) {
    const auto start=reinterpret_cast<std::uintptr_t>(&value.backend());
    const auto limbs=reinterpret_cast<std::uintptr_t>(value.backend().limbs());
    if(limbs>=start && limbs-start<sizeof(value.backend()))return 0;
    return value.backend().capacity()*sizeof(boost::multiprecision::limb_type);
}
inline std::size_t number_heap_bytes(const Number& value) {
    const auto* integer=std::get_if<Integer>(&value.value());
    return integer?integer_heap_bytes(*integer):0;
}
template<class Variables> Integer variable_storage(const Variables& variables) {
    Integer bytes=Integer(variables.capacity())*sizeof(Integer);
    for(const auto& variable:variables)bytes+=integer_heap_bytes(variable);
    return bytes;
}
template<class Entries> Integer entry_storage(const Entries& entries) {
    // Ordered-map node links, color/alignment: conservative four-pointer model.
    Integer bytes=Integer(entries.size())*(sizeof(typename Entries::value_type)+4*sizeof(void*));
    for(const auto& [key,value]:entries)bytes+=integer_heap_bytes(key)+number_heap_bytes(value);
    return bytes;
}
}
