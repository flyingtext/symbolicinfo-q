#include "representation/individual/back/packed-storage-bulk-updates/strategy.hpp"
#include "representation/individual/back/packed_storage.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
#include <algorithm>
#include <iterator>
#include <mutex>
#include <limits>
#include <stdexcept>

namespace carrier::detail {
struct StorageData {
    Integer payload = 0;
    std::vector<Real> scalars;
    std::size_t count = 0, extent = 0;
    mutable std::once_flag indexed;
    mutable std::shared_ptr<const std::vector<unsigned char>> bytes;
};
namespace {
std::size_t checked_add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) throw std::length_error("bit width overflow");
    return a + b;
}
std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) throw std::length_error("bit offset overflow");
    return a * b;
}
Integer mask(std::size_t width) { return (Integer(1) << width) - 1; }
Integer zigzag(const Integer& v) { return v < 0 ? Integer(-2*v - 1) : Integer(2*v); }
Integer unzigzag(const Integer& v) { return (v & 1) != 0 ? Integer(-(v/2) - 1) : Integer(v/2); }
std::size_t value_width(const Layout& layout) { return checked_add(checked_mul(layout.components, layout.component_bits), 2); }
std::size_t record_width(const Layout& layout) { return checked_add(layout.key_bits, value_width(layout)); }
void validate(const Layout& layout) {
    if (!layout.component_bits || (layout.components != 1 && layout.components != 2))
        throw std::invalid_argument("component_bits >= 1 and components in {1, 2} required");
    if (layout.adaptive && layout.dense()) throw std::invalid_argument("automatic layout must be sparse");
    (void)record_width(layout);
}
void key_valid(const Layout& layout, const Integer& key) {
    if (layout.adaptive) return;
    Integer offset = key - layout.key_lower;
    if (offset < 0 || (!layout.dense() && offset >= mask(layout.key_bits)))
        throw std::out_of_range("key outside declared layout");
}
using Bytes = std::vector<unsigned char>;

std::shared_ptr<const Bytes> index_storage(const StorageData& storage,bool reuse=true) {
    return optimization::PackedIndex::get(storage.payload,storage.indexed,storage.bytes,reuse);
}
Integer record(const StorageData& storage, const Layout& layout, std::size_t slot, const Bytes* bytes = nullptr) {
    return optimization::PackedRecord::read(storage.payload,record_width(layout),slot,storage.extent,bytes);
}
Number decode(const StorageData& storage, const Layout& layout, Integer encoded) {
    Integer kind = encoded & 3;
    encoded >>= 2;
    Integer second = layout.components == 2 ? Integer(encoded & mask(layout.component_bits)) : Integer(0);
    if (layout.components == 2) encoded >>= layout.component_bits;
    Integer first = encoded & mask(layout.component_bits);
    if (kind == 0) return unzigzag(first);
    if (kind == 1) return storage.scalars.at(detail::index(first));
    if (kind == 2 && layout.components == 2)
        return Complex{storage.scalars.at(detail::index(first)), storage.scalars.at(detail::index(second))};
    throw std::logic_error("invalid internal scalar tag");
}
Integer encode(StorageData& storage, const Layout& layout, const Number& value) {
    Integer first, second = 0, kind = 0;
    const auto put_scalar = [&](const Real& r) -> Integer {
        Integer id = storage.scalars.size();
        if (id > mask(layout.component_bits)) throw std::overflow_error("scalar table exceeds component width");
        storage.scalars.push_back(r);
        return id;
    };
    if (const auto* i = std::get_if<Integer>(&value.value())) first = zigzag(*i);
    else if (const auto* r = std::get_if<Real>(&value.value())) { first = put_scalar(*r); kind = 1; }
    else {
        if (layout.components != 2) throw std::invalid_argument("complex storage requires two components");
        const auto& c = std::get<Complex>(value.value());
        first = put_scalar(c.real); second = put_scalar(c.imag); kind = 2;
    }
    if (first > mask(layout.component_bits)) throw std::overflow_error("integer exceeds component width");
    Integer encoded = first;
    if (layout.components == 2) encoded = (encoded << layout.component_bits) | second;
    return Integer((encoded << 2) | kind);
}
std::map<Integer, Number> unpack(const StorageData& storage, const Layout& layout,bool indexed) {
    std::map<Integer, Number> result;
    auto bytes = indexed?index_storage(storage):std::shared_ptr<const Bytes>{};
    for (std::size_t slot = 0; slot < storage.extent; ++slot) {
        Integer r = record(storage, layout, slot, bytes.get());
        if (layout.dense()) {
            if (r != 0) result.emplace(layout.key_lower + slot, decode(storage, layout, Integer(r - 1)));
        } else {
            Integer key = (r >> value_width(layout)) - 1 + layout.key_lower;
            result.emplace(std::move(key), decode(storage, layout, Integer(r & mask(value_width(layout)))));
        }
    }
    return result;
}
std::shared_ptr<const StorageData> pack(const Layout& layout, const std::map<Integer, Number>& values,const optimization::Policy& policy) {
    auto storage = std::make_shared<StorageData>();
    optimization::PackedPayload payload(policy.enabled("0018"));
    for (const auto& [key, value] : values) {
        key_valid(layout, key);
        Integer r = encode(*storage, layout, value);
        std::size_t slot;
        if (layout.dense()) { slot = detail::index(Integer(key - layout.key_lower)); ++r; }
        else {
            slot = storage->count;
            r |= (key - layout.key_lower + 1) << value_width(layout);
        }
        auto extent = checked_add(slot, 1);
        // Validate the end offset as well as the record start.
        (void)checked_mul(extent, record_width(layout));
        const auto shift=checked_mul(slot,record_width(layout));
        payload.append(r,shift);
        storage->extent = std::max(storage->extent, extent);
        ++storage->count;
    }
    storage->payload=payload.finish();
    return storage;
}
std::optional<Number> stored(const StorageData& storage, const Layout& layout, const Integer& key, const Bytes* bytes,bool indexed) {
    key_valid(layout, key);
    if (layout.dense()) {
        Integer offset = key - layout.key_lower;
        // Missing remote slots need no allocation and no narrowing conversion.
        if (offset >= storage.extent) return {};
        Integer r = record(storage, layout, detail::index(offset), bytes);
        if (r == 0) return {};
        return decode(storage, layout, Integer(r - 1));
    }
    Integer target = key - layout.key_lower + 1;
    std::size_t lo = 0, hi = storage.extent;
    // A temporary buffer avoids repeated shifts of the complete payload.
    auto temporary = bytes || !indexed ? std::shared_ptr<const Bytes>{} : index_storage(storage);
    if (!bytes) bytes = temporary.get();
    while (lo < hi) {
        auto mid = lo + (hi-lo)/2;
        Integer r = record(storage, layout, mid, bytes);
        Integer k = r >> value_width(layout);
        if (k < target) lo = mid + 1;
        else if (k > target) hi = mid;
        else return decode(storage, layout, Integer(r & mask(value_width(layout))));
    }
    return {};
}
}

PackedStorage::PackedStorage(Layout layout, const Values& values,optimization::Policy policy) : layout_(std::move(layout)),policy_(policy) {
    validate(layout_);
    if (layout_.adaptive && !values.empty()) {
        layout_.key_lower = std::min(layout_.key_lower, values.begin()->first);
        Integer largest = values.rbegin()->first-layout_.key_lower+1;
        layout_.key_bits = std::max(layout_.key_bits, static_cast<std::size_t>(boost::multiprecision::msb(largest))+1);
        Integer scalar_count = 0;
        for (const auto& [key, value] : values) {
            (void)key;
            if (const auto* integer = std::get_if<Integer>(&value.value())) {
                auto encoded = zigzag(*integer);
                if (encoded != 0) layout_.component_bits = std::max(layout_.component_bits,
                    static_cast<std::size_t>(boost::multiprecision::msb(encoded))+1);
            } else if (std::holds_alternative<Complex>(value.value())) {
                layout_.components = 2; scalar_count += 2;
            } else ++scalar_count;
        }
        if (scalar_count > 1) layout_.component_bits = std::max(layout_.component_bits,
            static_cast<std::size_t>(boost::multiprecision::msb(Integer(scalar_count-1)))+1);
        validate(layout_);
    }
    data_ = pack(layout_, values,policy);
}
std::optional<Number> PackedStorage::at(const Integer& key, const Bytes* bytes) const {
    const bool indexed=policy_.enabled("0018");
    return stored(*data_, layout_, key,indexed?bytes:nullptr,indexed);
}
PackedStorage::Values PackedStorage::values() const { return unpack(*data_, layout_,policy_.enabled("0018")); }
void PackedStorage::visit(const std::function<void(const Integer&, const Number&)>& visitor) const {
    auto bytes = policy_.enabled("0018")?index_bytes():std::shared_ptr<const Bytes>{};
    for (std::size_t slot = 0; slot < data_->extent; ++slot) {
        Integer r = record(*data_, layout_, slot, bytes.get());
        if (layout_.dense()) {
            if (r != 0) visitor(Integer(layout_.key_lower+slot), decode(*data_, layout_, Integer(r-1)));
        } else {
            Integer key = (r >> value_width(layout_))-1+layout_.key_lower;
            visitor(key, decode(*data_, layout_, Integer(r & mask(value_width(layout_)))));
        }
    }
}
std::shared_ptr<const PackedStorage::Bytes> PackedStorage::index_bytes() const { return index_storage(*data_,policy_.enabled("0018")); }
const Integer& PackedStorage::payload() const { return data_->payload; }
std::size_t PackedStorage::size() const { return data_->count; }
std::size_t PackedStorage::scalar_count() const { return data_->scalars.size(); }
void PackedStorage::validate_key(const Integer& key) const { key_valid(layout_, key); }
} // namespace carrier::detail
