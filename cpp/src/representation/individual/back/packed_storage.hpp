#pragma once
#include "carrier/representation/individual/back/layout.hpp"
#include <map>
#include "carrier/common/optimization/policy.hpp"
#include <memory>
#include <optional>
#include <vector>
#include <functional>

namespace carrier::detail {
struct StorageData;

// Internal immutable storage object. Encoding details never escape the backend.
class PackedStorage final {
public:
    using Values = std::map<Integer, Number>;
    using Bytes = std::vector<unsigned char>;
    explicit PackedStorage(Layout layout, const Values& values = {}, optimization::Policy policy = {});
    std::optional<Number> at(const Integer& key, const Bytes* index = nullptr) const;
    Values values() const;
    PackedStorage with_optimizations(optimization::Policy policy) const {auto result=*this;result.policy_=std::move(policy);return result;}
    void visit(const std::function<void(const Integer&, const Number&)>& visitor) const;
    std::shared_ptr<const Bytes> index_bytes() const;
    const Integer& payload() const;
    std::size_t size() const;
    std::size_t scalar_count() const;
    void validate_key(const Integer& key) const;
    const Layout& layout() const noexcept { return layout_; }
private:
    Layout layout_;
    optimization::Policy policy_;
    std::shared_ptr<const StorageData> data_;
};
} // namespace carrier::detail
