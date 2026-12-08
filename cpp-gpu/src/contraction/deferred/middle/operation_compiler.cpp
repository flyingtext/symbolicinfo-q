#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/deferred/middle/operation_compiler.hpp"
#include <algorithm>
#include <set>

namespace carrier {
namespace {
bool parity(Integer mask) { bool odd = false; while (mask != 0) { odd = !odd; mask &= mask - 1; } return odd; }
Integer unit(std::size_t position) { return Integer(1) << position; }
Integer row(const std::map<std::size_t, Integer>& rows, std::size_t position) {
    auto it = rows.find(position);
    return it == rows.end() ? unit(position) : it->second;
}
void put(std::map<std::size_t, Integer>& rows, std::size_t position, Integer value) {
    if (value == unit(position)) rows.erase(position);
    else rows[position] = std::move(value);
}
Integer column(const std::map<std::size_t, Integer>& rows, std::size_t position) {
    Integer result = rows.contains(position) ? Integer(0) : unit(position);
    for (const auto& [r, mask] : rows)
        if ((mask & unit(position)) != 0) result |= unit(r);
    return result;
}
Integer linear(const std::map<std::size_t, Integer>& rows, const Integer& x) {
    Integer y = x;
    for (const auto& [r, mask] : rows)
        if (((x & unit(r)) != 0) != parity(Integer(mask & x))) y ^= unit(r);
    return y;
}
bool affine_primitive(const Operation& operation) {
    if (const auto* f = std::get_if<Flip>(&operation))
        return f->control == 0 || (f->control & (f->control - 1)) == 0;
    if (const auto* s = std::get_if<Swap>(&operation)) return s->control == 0;
    return false;
}
std::map<std::size_t, Integer> compose_rows(const std::map<std::size_t, Integer>& after,
                                          const std::map<std::size_t, Integer>& before) {
    std::set<std::size_t> touched;
    for (const auto& [r, value] : after) { (void)value; touched.insert(r); }
    for (const auto& [r, value] : before) { (void)value; touched.insert(r); }
    std::map<std::size_t, Integer> result;
    for (auto r : touched) {
        Integer m = row(after, r), composed = 0;
        while (m != 0) {
            const auto c = static_cast<std::size_t>(boost::multiprecision::lsb(m));
            composed ^= row(before, c); m &= m - 1;
        }
        put(result, r, composed);
    }
    return result;
}
Affine compose(const Affine& after, const Affine& before) {
    Affine result;
    result.rows = compose_rows(after.rows, before.rows);
    result.offset = linear(after.rows, before.offset) ^ after.offset;
    result.inverse_rows = compose_rows(before.inverse_rows, after.inverse_rows);
    result.inverse_offset = linear(before.inverse_rows, after.inverse_offset) ^ before.inverse_offset;
    return result;
}
void fold(Affine& a, const Operation& operation) {
    if (const auto* f = std::get_if<Flip>(&operation)) {
        const auto t = detail::index(f->target);
        if (f->control == 0) {
            a.offset ^= unit(t);
            a.inverse_offset ^= column(a.inverse_rows, t);
        } else {
            const auto c = static_cast<std::size_t>(boost::multiprecision::msb(f->control));
            put(a.rows, t, Integer(row(a.rows, t) ^ row(a.rows, c)));
            if ((a.offset & unit(c)) != 0) a.offset ^= unit(t);
            std::set<std::size_t> touched{t};
            for (const auto& [r, unused] : a.inverse_rows) { (void)unused; touched.insert(r); }
            for (auto r : touched) {
                Integer mask = row(a.inverse_rows, r);
                if ((mask & unit(t)) != 0) mask ^= unit(c);
                put(a.inverse_rows, r, std::move(mask));
            }
        }
    } else {
        const auto& s = std::get<Swap>(operation);
        auto x = detail::index(s.first), y = detail::index(s.second);
        Integer rx = row(a.rows, x), ry = row(a.rows, y);
        put(a.rows, x, ry); put(a.rows, y, rx);
        if (((a.offset & unit(x)) != 0) != ((a.offset & unit(y)) != 0))
            a.offset ^= unit(x) | unit(y);
        std::set<std::size_t> touched{x, y};
        for (const auto& [r, unused] : a.inverse_rows) { (void)unused; touched.insert(r); }
        for (auto r : touched) {
            Integer mask = row(a.inverse_rows, r);
            if (((mask & unit(x)) != 0) != ((mask & unit(y)) != 0)) mask ^= unit(x) | unit(y);
            put(a.inverse_rows, r, std::move(mask));
        }
    }
}
void append_once(std::vector<Operation>& operations, Operation operation, const optimization::NumberProduct& product) {
    if (const auto* v = std::get_if<ValueTransform>(&operation)) {
        if (v->where.is_empty() || (v->scale.is_one() && v->offset.is_zero())) return;
        // Global scaling commutes with key maps and other pure scalings.
        if (v->where.is_all() && v->offset.is_zero() &&
            std::all_of(operations.begin(), operations.end(), [](const Operation& op) {
                const auto* x = std::get_if<ValueTransform>(&op);
                return !x || x->offset.is_zero();
            })) {
            for (auto it = operations.begin(); it != operations.end(); ++it) {
                auto* x = std::get_if<ValueTransform>(&*it);
                if (x && x->where.is_all()) {
                    x->scale = product(x->scale, v->scale);
                    if (x->scale.is_one()) operations.erase(it);
                    return;
                }
            }
        }
        // Additions may be merged across other additions, but not key maps.
        if (v->scale.is_one() && std::all_of(operations.begin(), operations.end(), [](const Operation& op) {
                const auto* x = std::get_if<ValueTransform>(&op);
                return x && x->scale.is_one();
            })) {
            for (auto it = operations.begin(); it != operations.end(); ++it) {
                auto& x = std::get<ValueTransform>(*it);
                if (x.where == v->where) {
                    x.offset = x.offset + v->offset;
                    if (x.offset.is_zero()) operations.erase(it);
                    return;
                }
            }
        }
        if (!operations.empty()) {
            if (auto* x = std::get_if<ValueTransform>(&operations.back()); x && x->where == v->where) {
                x->offset = product(v->scale,x->offset) + v->offset;
                x->scale = product(v->scale,x->scale);
                if (x->scale.is_one() && x->offset.is_zero()) operations.pop_back();
                return;
            }
        }
    } else {
        if (const auto* s = std::get_if<Swap>(&operation); s && s->first == s->second) return;
        if (const auto* incoming = std::get_if<Affine>(&operation)) {
            Affine a = *incoming;
            if (!operations.empty() && std::holds_alternative<Affine>(operations.back())) {
                a = compose(a, std::get<Affine>(operations.back())); operations.pop_back();
            }
            if (!a.rows.empty() || a.offset != 0) operations.emplace_back(std::move(a));
            return;
        }
        if (affine_primitive(operation)) {
            Affine a;
            if (!operations.empty() && std::holds_alternative<Affine>(operations.back())) {
                a = std::get<Affine>(operations.back()); operations.pop_back();
            }
            fold(a, operation);
            if (!a.rows.empty() || a.offset != 0) operations.emplace_back(std::move(a));
            return;
        }
        if (!operations.empty() && operations.back() == operation) { operations.pop_back(); return; }
    }
    operations.push_back(std::move(operation));
}
}

OperationCompileCheckpoint::OperationCompileCheckpoint(std::vector<Operation> operations, optimization::Policy policy)
    : optimizations_(policy), current_(std::move(operations)), complete_(current_.empty()) {}

std::vector<Operation> OperationCompileCheckpoint::expression() const {
    if (phase_ != Phase::fold || complete_) return current_;
    auto result = next_;
    result.insert(result.end(), current_.begin() + cursor_, current_.end());
    return result;
}

OperationCompileCheckpoint OperationCompileCheckpoint::advance(Integer work_budget) const {
    if (work_budget < 0) throw std::invalid_argument("negative contraction budget");
    auto result = *this;
    while (work_budget > 0 && !result.complete_) {
        result.tick();
        --work_budget;
        ++result.work_;
    }
    return result;
}

void OperationCompileCheckpoint::tick() {
    const optimization::NumberProduct product(optimizations_);
    if (phase_ == Phase::inspect) {
        if (cursor_ < current_.size()) {
            const auto* v = std::get_if<ValueTransform>(&current_[cursor_++]);
            if (v && !v->offset.is_zero()) pure_ = false;
            return;
        }
        cursor_ = 0;
        phase_ = pure_ ? Phase::reorder : Phase::fold;
    } else if (phase_ == Phase::reorder) {
        if (cursor_ < current_.size()) {
            const auto& op = current_[cursor_++];
            const auto* v = std::get_if<ValueTransform>(&op);
            if (v && v->where.is_all()) scale_ = product(scale_,v->scale);
            else next_.push_back(op);
            return;
        }
        if (!scale_.is_one())
            next_.insert(next_.begin(), ValueTransform{Predicate::every(), scale_, 0});
        current_ = std::move(next_);
        next_.clear();
        cursor_ = 0;
        phase_ = Phase::fold;
    } else {
        if (cursor_ < current_.size()) {
            append_once(next_, current_[cursor_],product);
            ++cursor_;
            return;
        }
        ++passes_;
        // Equality of the entire expression is required: equal lengths can
        // still hide changed affine maps or newly exposed contractions.
        complete_ = next_ == current_;
        current_ = std::move(next_);
        next_.clear();
        cursor_ = 0;
        pure_ = true;
        scale_ = 1;
        phase_ = Phase::inspect;
    }
}

std::vector<Operation> OperationCompiler::compile(const std::vector<Operation>& operations, optimization::Policy policy) {
    OperationCompileCheckpoint state(operations,policy);
    // Same state machine as resumable execution, without checkpoint copies.
    while (!state.complete_) { state.tick(); ++state.work_; }
    return state.expression();
}
} // namespace carrier
