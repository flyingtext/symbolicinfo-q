#include "carrier/dynamics/deferred/front/carrier_map_session.hpp"

namespace carrier {

CarrierMapSession CarrierMap::session() const { return CarrierMapSession(*this); }

CarrierMapSession::CarrierMapSession(const CarrierMap& source) : current_(source) {}
CarrierMapSession& CarrierMapSession::append(Operation operation) {
    std::lock_guard lock(mutex_); pending_.push_back(std::move(operation)); return *this;
}
CarrierMapSession& CarrierMapSession::modulate(Predicate where, Number operand, Arithmetic op) {
    return append(detail::modulation(std::move(where), std::move(operand), op));
}
CarrierMapSession& CarrierMapSession::flip(Integer target, Integer control) {
    return append(detail::flip(std::move(target), std::move(control)));
}
CarrierMapSession& CarrierMapSession::swap(Integer first, Integer second, Integer control) {
    return append(detail::swap(std::move(first), std::move(second), std::move(control)));
}
CarrierMapSession& CarrierMapSession::rollback() { std::lock_guard compiling(compilation_mutex_); std::lock_guard lock(mutex_); pending_.clear(); return *this; }
std::vector<Operation> CarrierMapSession::pending() const { std::lock_guard lock(mutex_); return pending_; }
CarrierMap CarrierMapSession::compile() {
    std::lock_guard compiling(compilation_mutex_);
    auto snapshot=[&] {std::lock_guard lock(mutex_);return std::pair{current_,pending_};}();
    auto result=snapshot.first.apply(snapshot.second);
    std::lock_guard lock(mutex_);
    current_=result;
    pending_.erase(pending_.begin(),pending_.begin()+snapshot.second.size());
    return result;
}
} // namespace carrier
