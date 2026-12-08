#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
#include "carrier/representation/individual/back/layout.hpp"
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <functional>

namespace carrier {

class CarrierMapSession;
class CarrierMapCompilation;

// Representation backend. No phase register or dynamics inheritance.
// Readers retain an immutable state; writers publish a complete replacement.
class CarrierMap {
public:
    using Item = std::pair<Integer, Number>;
    using Items = std::vector<Item>;
    explicit CarrierMap(Layout layout = {}, std::optional<Number> base = {});
    CarrierMap(const CarrierMap&);
    CarrierMap& operator=(const CarrierMap&);

    Number at(const Integer& key) const;
    std::optional<Number> get(const Integer& key) const;
    bool contains(const Integer& key) const;
    Items items() const;
    CarrierMap with_optimizations(optimization::Policy policy) const;
    optimization::Policy optimizations() const;
    void visit(const std::function<void(const Integer&, const Number&)>& visitor) const;
    std::size_t size() const;
    Layout layout() const;
    Integer payload() const;
    std::size_t scalar_count() const;
    std::vector<Operation> operations() const;
    std::optional<Number> base() const;

    CarrierMap& set(Integer key, Number value);
    CarrierMap& update(const Items& items);
    CarrierMap& update(const CarrierMap& other);
    CarrierMap& erase(const Integer& key);
    CarrierMap& clear();
    CarrierMap& set_base(std::optional<Number> base);
    CarrierMap& modulate(Predicate where, Number operand, Arithmetic op = Arithmetic::add);
    CarrierMap& flip(Integer target, Integer control = 0);
    CarrierMap& swap(Integer first, Integer second, Integer control = 0);
    CarrierMap& clear_operations();
    CarrierMap& index();
    CarrierMap& compact();
    bool indexed() const;

    CarrierMap compile() const;        // Still a deferred representation.
    CarrierMapCompilation compilation() const;
    CarrierMap materialize() const;    // Explicit enumeration; rejects a nonempty plan with base.
    CarrierMap& flush();               // Atomic in-place materialization.
    CarrierMapSession session() const;

private:
    struct State;
    mutable std::shared_mutex mutex_;
    std::shared_ptr<const State> state_;
    explicit CarrierMap(std::shared_ptr<const State> state);
    std::shared_ptr<const State> snapshot() const;
    CarrierMap& append(Operation operation);
    CarrierMap apply(const std::vector<Operation>& operations) const;
    static std::shared_ptr<const State> materialized(const State&);
    friend class CarrierMapSession;
    friend class SessionCompiler;
    friend class CarrierMapCompilation;
};

} // namespace carrier
