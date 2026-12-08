#include "representation/individual/back/packed-storage-bulk-updates/strategy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/representation/deferred/middle/carrier_map.hpp"
#include "carrier/dynamics/deferred/front/carrier_map_compilation.hpp"
#include "representation/individual/back/packed_storage.hpp"
#include <stdexcept>
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/deferred/middle/operation_compiler.hpp"
#include "carrier/contraction/individual/back/point_evaluator.hpp"

namespace carrier {
namespace {
Number unapply(const PointEvaluator::Resolution& resolved, const Number& value) {
    if (resolved.scale.is_zero()) throw std::domain_error("cannot write through a zero scale");
    if(resolved.scale.is_one() && resolved.offset.is_zero()) return value;
    return (value - resolved.offset) / resolved.scale;
}
}

struct CarrierMap::State {
    explicit State(Layout config) : layout(std::move(config)),
        storage(std::make_shared<detail::PackedStorage>(layout)) {}
    optimization::Policy optimizations;
    Layout layout;
    std::shared_ptr<const detail::PackedStorage> storage;
    std::shared_ptr<const detail::PackedStorage::Bytes> index;
    std::optional<Number> base;
    std::vector<Operation> operations;
};

CarrierMap::CarrierMap(Layout layout, std::optional<Number> base) {
    auto s = std::make_shared<State>(std::move(layout)); s->base = std::move(base); state_ = s;
}
CarrierMap::CarrierMap(std::shared_ptr<const State> state) : state_(std::move(state)) {}
std::shared_ptr<const CarrierMap::State> CarrierMap::snapshot() const {
    std::shared_lock lock(mutex_); return state_;
}
CarrierMap::CarrierMap(const CarrierMap& source) : state_(source.snapshot()) {}
CarrierMap& CarrierMap::operator=(const CarrierMap& source) {
    auto state = source.snapshot();
    std::unique_lock lock(mutex_); state_ = std::move(state); return *this;
}
Number CarrierMap::at(const Integer& key) const {
    auto s = snapshot();
    if(s->operations.empty()) {
        auto value=s->storage->at(key,s->index.get());
        if(!value) value=s->base;
        if(!value) throw std::out_of_range("key not found");
        return *value;
    }
    auto resolved = PointEvaluator::resolve(s->operations, key, s->optimizations);
    auto value = s->storage->at(resolved.key, s->index.get());
    if (!value) value = s->base;
    if (!value) throw std::out_of_range("key not found");
    const optimization::NumberProduct product(s->optimizations);
    return product(resolved.scale,*value) + resolved.offset;
}
std::optional<Number> CarrierMap::get(const Integer& key) const {
    try { return at(key); } catch (const std::out_of_range&) { return {}; }
}
bool CarrierMap::contains(const Integer& key) const { return get(key).has_value(); }
CarrierMap CarrierMap::with_optimizations(optimization::Policy policy) const {
    auto next=std::make_shared<State>(*snapshot());
    next->optimizations=std::move(policy);
    next->storage=std::make_shared<detail::PackedStorage>(next->storage->with_optimizations(next->optimizations));
    return CarrierMap(next);
}
optimization::Policy CarrierMap::optimizations() const {return snapshot()->optimizations;}
CarrierMap::Items CarrierMap::items() const {
    auto s = snapshot(); Items result; result.reserve(s->storage->size());
    s->storage->visit([&](const Integer& key,const Number& value){result.emplace_back(key,value);});
    if(s->operations.empty()) return result;
    Parallel::for_each(result.size(),256,[&](std::size_t i) {
        result[i]=PointEvaluator::forward(s->operations,result[i].first,result[i].second,s->optimizations);
    },s->optimizations);
    return result;
}
void CarrierMap::visit(const std::function<void(const Integer&, const Number&)>& visitor) const {
    auto s = snapshot();
    if(s->operations.empty()) {s->storage->visit(visitor);return;}
    s->storage->visit([&](const Integer& key, const Number& value) {
        auto visible = PointEvaluator::forward(s->operations, key, value, s->optimizations);
        visitor(visible.first, visible.second);
    });
}
std::size_t CarrierMap::size() const { return snapshot()->storage->size(); }
Layout CarrierMap::layout() const { return snapshot()->layout; }
Integer CarrierMap::payload() const { return snapshot()->storage->payload(); }
std::size_t CarrierMap::scalar_count() const { return snapshot()->storage->scalar_count(); }
std::vector<Operation> CarrierMap::operations() const { return snapshot()->operations; }
std::optional<Number> CarrierMap::base() const { return snapshot()->base; }
bool CarrierMap::indexed() const { return bool(snapshot()->index); }
CarrierMap& CarrierMap::set(Integer key, Number value) { return update(Items{{std::move(key), std::move(value)}}); }
CarrierMap& CarrierMap::update(const Items& items) {
    if(items.empty()) return *this;
    std::unique_lock lock(mutex_);
    auto next = std::make_shared<State>(*state_);
    auto values=optimization::PackedUpdates(next->optimizations).execute(next->storage->values(),items,
        [&](auto& output,const auto& item) {
            const auto& [key,value]=item;
            if(next->operations.empty()) {
                next->storage->validate_key(key);output.insert_or_assign(key,value);return;
            }
            auto resolved=PointEvaluator::resolve(next->operations,key,next->optimizations);
            next->storage->validate_key(resolved.key);
            output.insert_or_assign(resolved.key,unapply(resolved,value));
        });
    next->storage = std::make_shared<detail::PackedStorage>(next->layout, values,next->optimizations);
    next->layout = next->storage->layout();
    if (next->index) next->index = next->storage->index_bytes();
    state_ = next; return *this;
}
CarrierMap& CarrierMap::update(const CarrierMap& other) { return update(other.items()); }
CarrierMap& CarrierMap::erase(const Integer& key) {
    std::unique_lock lock(mutex_); auto next = std::make_shared<State>(*state_);
    auto resolved = PointEvaluator::resolve(next->operations, key, next->optimizations);
    auto values = next->storage->values();
    if (values.erase(resolved.key) == 0) throw std::out_of_range("key not stored");
    next->storage = std::make_shared<detail::PackedStorage>(next->layout, values,next->optimizations);
    next->layout = next->storage->layout();
    if (next->index) next->index = next->storage->index_bytes();
    state_ = next; return *this;
}
CarrierMap& CarrierMap::clear() {
    std::unique_lock lock(mutex_); auto next = std::make_shared<State>(*state_);
    next->storage = std::make_shared<detail::PackedStorage>(next->layout,detail::PackedStorage::Values{},next->optimizations);
    if (next->index) next->index = next->storage->index_bytes();
    state_ = next; return *this;
}
CarrierMap& CarrierMap::set_base(std::optional<Number> base) {
    std::unique_lock lock(mutex_); auto next = std::make_shared<State>(*state_);
    next->base = std::move(base); state_ = next; return *this;
}
CarrierMap& CarrierMap::append(Operation operation) {
    std::unique_lock lock(mutex_); auto next = std::make_shared<State>(*state_);
    next->operations.push_back(std::move(operation));
    next->operations = OperationCompiler::compile(next->operations,next->optimizations); state_ = next; return *this;
}
CarrierMap& CarrierMap::modulate(Predicate where, Number operand, Arithmetic op) {
    return append(detail::modulation(std::move(where), std::move(operand), op));
}
CarrierMap& CarrierMap::flip(Integer target, Integer control) { return append(detail::flip(std::move(target), std::move(control))); }
CarrierMap& CarrierMap::swap(Integer first, Integer second, Integer control) {
    return append(detail::swap(std::move(first), std::move(second), std::move(control)));
}
CarrierMap& CarrierMap::clear_operations() {
    std::unique_lock lock(mutex_); auto next = std::make_shared<State>(*state_);
    next->operations.clear(); state_ = next; return *this;
}
CarrierMap& CarrierMap::index() {
    std::unique_lock lock(mutex_); auto next = std::make_shared<State>(*state_);
    next->index = next->storage->index_bytes(); state_ = next; return *this;
}
CarrierMap& CarrierMap::compact() {
    std::unique_lock lock(mutex_); auto next = std::make_shared<State>(*state_);
    next->index.reset(); state_ = next; return *this;
}
CarrierMapCompilation CarrierMap::compilation() const { return CarrierMapCompilation(*this); }
CarrierMap CarrierMapCompilation::snapshot() const {
    auto next = std::make_shared<CarrierMap::State>(*source_.snapshot());
    next->operations = checkpoint_.expression();
    return CarrierMap(next);
}
CarrierMap CarrierMap::compile() const { return apply({}); }
CarrierMap CarrierMap::apply(const std::vector<Operation>& operations) const {
    auto next = std::make_shared<State>(*snapshot());
    next->operations.insert(next->operations.end(), operations.begin(), operations.end());
    next->operations = OperationCompiler::compile(next->operations,next->optimizations);
    return CarrierMap(next);
}
std::shared_ptr<const CarrierMap::State> CarrierMap::materialized(const State& state) {
    auto next = std::make_shared<State>(state);
    if (next->operations.empty()) return next;
    if (next->base) throw std::domain_error("cannot enumerate a base-backed map");
    std::map<Integer, Number> values;
    next->storage->visit([&](const Integer& key,const Number& value) {
        auto item = PointEvaluator::forward(next->operations, key, value, next->optimizations);
        values.emplace(std::move(item.first), std::move(item.second));
    });
    next->storage = std::make_shared<detail::PackedStorage>(next->layout, values,next->optimizations);
    next->layout = next->storage->layout();
    next->operations.clear();
    if (next->index) next->index = next->storage->index_bytes();
    return next;
}
CarrierMap CarrierMap::materialize() const { return CarrierMap(materialized(*snapshot())); }
CarrierMap& CarrierMap::flush() {
    std::unique_lock lock(mutex_); state_ = materialized(*state_); return *this;
}
} // namespace carrier
