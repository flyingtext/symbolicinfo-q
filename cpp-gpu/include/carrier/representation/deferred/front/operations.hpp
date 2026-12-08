#pragma once
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
#include <map>
#include <optional>
#include <variant>
#include <vector>
#include <utility>

namespace carrier {

struct All { bool operator==(const All&) const = default; };
struct Parity { Integer mask; bool odd; bool operator==(const Parity&) const = default; };
struct Subcube { Integer mask, pattern; bool operator==(const Subcube&) const = default; };
struct Range { std::optional<Integer> lower, upper; bool operator==(const Range&) const = default; };
struct Modulo { Integer modulus, remainder; bool operator==(const Modulo&) const = default; };

class Predicate {
public:
    using Data = std::variant<All, Parity, Subcube, Range, Modulo>;
    const Data& data() const noexcept { return data_; }
    static Predicate every();
    static Predicate parity(Integer mask, bool odd = true);
    static Predicate subcube(Integer mask, Integer pattern);
    static Predicate between(std::optional<Integer> lower = {}, std::optional<Integer> upper = {});
    static Predicate modulo(Integer modulus, Integer remainder = 0);
    bool matches(const Integer& key, optimization::Policy policy = {}) const;
    bool is_all() const;
    bool is_empty() const;
    bool operator==(const Predicate&) const = default;
private:
    explicit Predicate(Data data) : data_(std::move(data)) {}
    Data data_;
};

enum class Arithmetic { add, subtract, multiply, divide };
struct ValueTransform {
    Predicate where;
    Number scale, offset;
    bool operator==(const ValueTransform&) const = default;
};
struct Flip { Integer target, control; bool operator==(const Flip&) const = default; };
struct Swap { Integer first, second, control; bool operator==(const Swap&) const = default; };
// Row indices are memory/bit offsets. Keys, masks and affine offsets remain cpp_int.
struct Affine {
    std::map<std::size_t, Integer> rows, inverse_rows;
    Integer offset = 0, inverse_offset = 0;
    bool operator==(const Affine&) const = default;
};
using Operation = std::variant<ValueTransform, Flip, Swap, Affine>;

namespace detail {
std::size_t index(const Integer& value);
Integer bit(const Integer& position);
ValueTransform modulation(Predicate where, Number operand, Arithmetic arithmetic);
Flip flip(Integer target, Integer control);
Swap swap(Integer first, Integer second, Integer control);
void map_key_in_place(const Operation&, Integer&, bool inverse = false);
Integer map_key(const Operation& operation, const Integer& key, bool inverse = false);

}
} // namespace carrier
