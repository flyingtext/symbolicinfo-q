#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>
namespace carrier::demo::sudoku {
using Board = std::vector<std::size_t>;
using Domains = std::vector<std::pair<std::size_t, Board>>;
constexpr auto unlimited = std::numeric_limits<std::size_t>::max();
struct Shape {
    std::size_t n, rows, cols;
    static Shape make(std::size_t n, std::optional<std::size_t> rows = {},
                      std::optional<std::size_t> cols = {});
    bool peers(std::size_t a, std::size_t b) const;
    bool valid(const Board &, const Board &clues) const;
    std::array<std::size_t, 3> groups(std::size_t cell) const;
    bool operator==(const Shape &) const = default;
};
struct Random {
    std::uint64_t state;
    std::uint64_t next();
    Real unit() { return Real(next() >> 40) * 0x1p-24f; }
    template <class T> void shuffle(std::vector<T> &values) {
        for (std::size_t i = values.size(); i > 1; --i) {
            const auto bound = std::uint64_t(i), threshold = (std::uint64_t(0) - bound) % bound;
            std::uint64_t draw;
            do {
                draw = next();
            } while (draw < threshold);
            std::swap(values[i - 1], values[draw % bound]);
        }
    }
    Board axis(std::size_t n, std::size_t block);
};
Board parse_puzzle(const std::string &, Shape);
std::pair<Board, Board> generate(Shape, std::uint64_t seed, std::size_t blanks);
std::string board_text(const Board &, std::size_t n);
std::optional<Domains> domains(Shape, const Board &);
std::optional<bool> filter_unit(const Board &cells, std::vector<Board> &domains, std::size_t n, optimization::Policy policy = {});
std::optional<Domains> propagate_domains(Shape, Board &, optimization::Policy policy = {});
inline bool propagate(Shape s, Board &b, optimization::Policy policy = {}) { return propagate_domains(s, b, policy).has_value(); }
struct Choice {
    std::size_t cell;
    Board values;
    std::size_t offset, bits;
    bool operator==(const Choice &) const = default;
};
struct Encoding {
    Shape shape;
    Board clues, base;
    std::vector<Choice> choices;
    std::size_t qubits = 0;
    optimization::Policy optimizations;
    static Encoding whole(Shape, Board, std::size_t budget = unlimited, optimization::Policy policy = {});
    static Encoding local(Shape, Board, std::size_t cells, std::size_t budget,
                          std::optional<double> conflict_budget, optimization::Policy policy = {});
    bool valid_codes(const Integer &) const;
    std::optional<Board> decode(const Integer &) const;
    bool viable(const Integer &) const;
    Real cost(const Integer &) const;
};
std::size_t cell_code(const Integer &, const Choice &);
double collision(Shape, const Choice &, std::size_t, const Board &);
double uniform_conflict_bound(const Encoding &);
std::string candidate_grid(const Encoding &, const Integer &, bool color = false, std::size_t row = 0,
                           std::size_t col = 0, std::size_t max_rows = unlimited,
                           std::size_t max_cols = unlimited);
std::string bitstring_label(const Integer &);
Integer decimal(const std::string &);
std::size_t host_count(const std::string &);
} // namespace carrier::demo::sudoku
