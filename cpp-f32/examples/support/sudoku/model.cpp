#include "carrier/contraction/deferred/back/sudoku-scratch/strategy.hpp"
#include "carrier/contraction/deferred/back/sudoku-scratch/proxy.hpp"
#include "model.hpp"
#include <cctype>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
namespace carrier::demo::sudoku {
Integer decimal(const std::string &s) {
    if (s.empty())
        throw std::invalid_argument("expected nonnegative decimal integer");
    Integer value = 0;
    for (char c : s) {
        if (c < '0' || c > '9')
            throw std::invalid_argument("expected nonnegative decimal integer: " + s);
        value = value * 10 + (c - '0');
    }
    return value;
}
std::size_t host_count(const std::string &s) {
    auto value = decimal(s);
    if (value > unlimited)
        throw std::out_of_range("integer exceeds host allocation range");
    return value.convert_to<std::size_t>();
}
Shape Shape::make(std::size_t n, std::optional<std::size_t> r, std::optional<std::size_t> c) {
    if (n < 1 || n > 256)
        throw std::invalid_argument("--size must be 1..=256 (host grid allocation limit)");
    if ((r && !*r) || (c && !*c))
        throw std::invalid_argument("box dimensions must be positive");
    if (!r && !c) {
        std::size_t d = 1;
        for (std::size_t i = 1; i * i <= n; ++i)
            if (n % i == 0)
                d = i;
        r = d;
        c = n / d;
    } else if (!r)
        r = n / *c;
    else if (!c)
        c = n / *r;
    if (!*r || !*c || *r > n || *c > n || *r * *c != n)
        throw std::invalid_argument("box-rows * box-cols must equal size");
    return {n, *r, *c};
}
bool Shape::peers(std::size_t a, std::size_t b) const {
    return a / n == b / n || a % n == b % n || (a / n / rows == b / n / rows && a % n / cols == b % n / cols);
}
std::array<std::size_t, 3> Shape::groups(std::size_t i) const {
    return {i / n, n + i % n, 2 * n + (i / n / rows) * (n / cols) + i % n / cols};
}
bool Shape::valid(const Board &b, const Board &clues) const {
    if (b.size() != n * n || clues.size() != b.size())
        return false;
    std::vector<bool> used(3 * n * (n + 1));
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (b[i] < 1 || b[i] > n || (clues[i] && clues[i] != b[i]))
            return false;
        for (auto g : groups(i)) {
            const auto k = g * (n + 1) + b[i];
            if (used[k])
                return false;
            used[k] = true;
        }
    }
    return true;
}
std::uint64_t Random::next() {
    state += 0x9e3779b97f4a7c15ULL;
    auto z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
Board Random::axis(std::size_t n, std::size_t block) {
    Board groups(n / block), out;
    std::iota(groups.begin(), groups.end(), 0);
    shuffle(groups);
    for (auto group : groups) {
        Board indices(block);
        std::iota(indices.begin(), indices.end(), group * block);
        shuffle(indices);
        out.insert(out.end(), indices.begin(), indices.end());
    }
    return out;
}
Board parse_puzzle(const std::string &s, Shape shape) {
    auto text = s;
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream in(text);
    std::vector<std::string> tokens;
    std::string word;
    while (in >> word)
        tokens.push_back(word);
    Board board;
    if (tokens.size() == shape.n * shape.n)
        for (const auto &token : tokens)
            board.push_back(token == "." ? 0 : host_count(token));
    else
        for (unsigned char c : s)
            if (!std::isspace(c)) {
                if (c == '.')
                    board.push_back(0);
                else if (std::isdigit(c))
                    board.push_back(c - '0');
                else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
                    board.push_back(std::toupper(c) - 'A' + 10);
                else
                    throw std::invalid_argument("invalid puzzle symbol");
            }
    if (board.size() != shape.n * shape.n ||
        std::any_of(board.begin(), board.end(), [&](auto v) { return v > shape.n; }))
        throw std::invalid_argument("puzzle must contain size*size entries in 0..=size");
    return board;
}
std::pair<Board, Board> generate(Shape s, std::uint64_t seed, std::size_t blanks) {
    if (blanks > s.n * s.n)
        throw std::invalid_argument("--blanks must be <= size*size");
    Random rng{seed};
    const auto rows = rng.axis(s.n, s.rows), cols = rng.axis(s.n, s.cols);
    Board digits(s.n);
    std::iota(digits.begin(), digits.end(), 1);
    rng.shuffle(digits);
    Board solution(s.n * s.n);
    for (std::size_t i = 0; i < solution.size(); ++i) {
        const auto r = rows[i / s.n], c = cols[i % s.n];
        solution[i] = digits[(r * s.cols + r / s.rows + c) % s.n];
    }
    auto puzzle = solution;
    Board cells(puzzle.size());
    std::iota(cells.begin(), cells.end(), 0);
    rng.shuffle(cells);
    for (std::size_t i = 0; i < blanks; ++i)
        puzzle[cells[i]] = 0;
    return {solution, puzzle};
}
std::string board_text(const Board &b, std::size_t n) {
    std::ostringstream out;
    auto width = std::to_string(n).size();
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (i % n)
            out << ' ';
        out << std::setw(width) << (b[i] ? std::to_string(b[i]) : ".");
        if ((i + 1) % n == 0)
            out << '\n';
    }
    return out.str();
}
std::optional<Domains> domains(Shape s, const Board &b) {
    if (b.size() != s.n * s.n)
        return {};
    std::vector<bool> used(3 * s.n * (s.n + 1));
    for (std::size_t i = 0; i < b.size(); ++i)
        if (b[i]) {
            if (b[i] > s.n)
                return {};
            for (auto g : s.groups(i)) {
                const auto p = g * (s.n + 1) + b[i];
                if (used[p])
                    return {};
                used[p] = true;
            }
        }
    Domains out;
    for (std::size_t i = 0; i < b.size(); ++i)
        if (!b[i]) {
            Board values;
            for (std::size_t v = 1; v <= s.n; ++v) {
                bool valid = true;
                for (auto g : s.groups(i))
                    valid &= !used[g * (s.n + 1) + v];
                if (valid)
                    values.push_back(v);
            }
            if (values.empty())
                return {};
            out.emplace_back(i, std::move(values));
        }
    return out;
}
std::optional<bool> filter_unit(const Board &cells, std::vector<Board> &ds, std::size_t n, optimization::Policy policy) {
    optimization::SudokuWorkspace<optimization::SudokuMatchingScratch> workspace(policy.enabled("0137"));
    auto& scratch=workspace.get();
    auto &matched = scratch.matched;
    matched.assign(n + 1, unlimited);
    auto &seen = scratch.seen;
    seen.assign(n + 1, 0);
    auto augment = [&](auto &&self, std::size_t i) -> bool {
        for (auto v : ds[cells[i]])
            if (!seen[v]) {
                seen[v] = true;
                if (matched[v] == unlimited || self(self, matched[v])) {
                    matched[v] = i;
                    return true;
                }
            }
        return false;
    };
    optimization::SudokuRecursion<bool(std::size_t),decltype(augment)> augment_call(policy.enabled("0137"),augment);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        std::fill(seen.begin(), seen.end(), false);
        if (!augment_call(i))
            return {};
    }
    auto &edges = scratch.edges;
    auto &reverse = scratch.reverse;
    edges.resize(cells.size());
    reverse.resize(cells.size());
    for (auto &row : edges)
        row.clear();
    for (auto &row : reverse)
        row.clear();
    for (std::size_t i = 0; i < cells.size(); ++i)
        for (auto v : ds[cells[i]]) {
            auto j = matched[v];
            if (j == unlimited)
                return {};
            edges[i].push_back(j);
            reverse[j].push_back(i);
        }
    auto &order = scratch.order;
    order.clear();
    auto &components = scratch.components;
    components.assign(cells.size(), unlimited);
    std::fill(seen.begin(), seen.end(), false);
    auto visit = [&](auto &&self, std::size_t i) -> void {
        if (seen[i])
            return;
        seen[i] = true;
        for (auto j : edges[i])
            self(self, j);
        order.push_back(i);
    };
    auto assign = [&](auto &&self, std::size_t i, std::size_t id) -> void {
        if (components[i] != unlimited)
            return;
        components[i] = id;
        for (auto j : reverse[i])
            self(self, j, id);
    };
    optimization::SudokuRecursion<void(std::size_t),decltype(visit)> visit_call(policy.enabled("0137"),visit);
    optimization::SudokuRecursion<void(std::size_t,std::size_t),decltype(assign)> assign_call(policy.enabled("0137"),assign);
    for (std::size_t i = 0; i < cells.size(); ++i)
        visit_call(i);
    for (auto i = order.rbegin(); i != order.rend(); ++i)
        assign_call(*i, *i);
    bool changed = false;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        auto &values = ds[cells[i]];
        const auto before = values.size();
        std::erase_if(values, [&](auto v) { return components[i] != components[matched[v]]; });
        changed |= before != values.size();
    }
    return changed;
}
std::optional<Domains> propagate_domains(Shape s, Board &b, optimization::Policy policy) {
    const auto n = s.n;
    optimization::SudokuWorkspace<optimization::SudokuPropagationScratch> workspace(policy.enabled("0137"));
    auto& scratch=workspace.get();
    for (;;) {
        auto ds = domains(s, b);
        if (!ds)
            return {};
        auto &counts = scratch.counts;
        counts.assign(3 * n * (n + 1), 0);
        auto &last = scratch.last;
        last.resize(counts.size());
        auto &present = scratch.present;
        present.assign(counts.size(), 0);
        for (std::size_t cell = 0; cell < b.size(); ++cell)
            if (b[cell])
                for (auto g : s.groups(cell))
                    present[g * (n + 1) + b[cell]] = true;
        for (const auto &[cell, values] : *ds)
            for (auto g : s.groups(cell))
                for (auto v : values) {
                    auto k = g * (n + 1) + v;
                    ++counts[k];
                    last[k] = cell;
                }
        bool changed = false;
        for (const auto &[cell, values] : *ds)
            if (values.size() == 1) {
                b[cell] = values[0];
                changed = true;
            }
        for (std::size_t g = 0; g < 3 * n; ++g)
            for (std::size_t v = 1; v <= n; ++v) {
                const auto k = g * (n + 1) + v;
                if (present[k])
                    continue;
                if (!counts[k])
                    return {};
                if (counts[k] == 1) {
                    auto cell = last[k];
                    if (!b[cell]) {
                        b[cell] = v;
                        changed = true;
                    } else if (b[cell] != v)
                        return {};
                }
            }
        if (changed)
            continue;
        auto &units = scratch.units;
        units.resize(3 * n);
        auto &reduced = scratch.reduced;
        reduced.resize(n * n);
        for (auto &row : units)
            row.clear();
        for (auto &row : reduced)
            row.clear();
        for (const auto &[cell, values] : *ds) {
            reduced[cell] = values;
            for (auto g : s.groups(cell))
                units[g].push_back(cell);
        }
        for (;;) {
            bool removed = false;
            for (const auto &cells : units) {
                auto pruned = filter_unit(cells, reduced, n, policy);
                if (!pruned)
                    return {};
                removed |= *pruned;
            }
            for (std::size_t source = 0; source < units.size(); ++source)
                for (std::size_t v = 1; v <= n; ++v) {
                    auto &supports = scratch.supports;
                    supports.clear();
                    for (auto cell : units[source])
                        if (std::find(reduced[cell].begin(), reduced[cell].end(), v) != reduced[cell].end())
                            supports.push_back(cell);
                    if (supports.empty())
                        continue;
                    for (auto target : s.groups(supports[0])) {
                        auto contains_group = [&](auto cell, auto group) {
                            auto gs = s.groups(cell);
                            return std::find(gs.begin(), gs.end(), group) != gs.end();
                        };
                        if (target == source ||
                            !std::all_of(supports.begin(), supports.end(),
                                         [&](auto cell) { return contains_group(cell, target); }))
                            continue;
                        for (auto cell : units[target])
                            if (!contains_group(cell, source)) {
                                auto &values = reduced[cell];
                                auto size = values.size();
                                std::erase(values, v);
                                if (values.empty())
                                    return {};
                                removed |= size != values.size();
                            }
                    }
                }
            if (!removed)
                break;
        }
        for (std::size_t cell = 0; cell < reduced.size(); ++cell)
            if (reduced[cell].size() == 1) {
                b[cell] = reduced[cell][0];
                changed = true;
            }
        if (!changed) {
            Domains out;
            for (std::size_t cell = 0; cell < reduced.size(); ++cell)
                if (!reduced[cell].empty())
                    out.emplace_back(cell, std::move(reduced[cell]));
            return out;
        }
    }
}
Encoding Encoding::whole(Shape shape, Board clues, std::size_t budget, optimization::Policy policy) {
    auto candidates = domains(shape, clues);
    if (!candidates)
        throw std::invalid_argument("contradictory givens or cell has no candidates");
    Encoding e{shape, clues, clues, {}, 0, policy};
    for (auto &[cell, values] : *candidates) {
        if (values.size() == 1)
            e.base[cell] = values[0];
        else {
            std::size_t bits = std::bit_width(values.size() - 1);
            e.choices.push_back({cell, std::move(values), e.qubits, bits});
            e.qubits += bits;
        }
    }
    if (e.qubits > budget)
        throw std::invalid_argument(
            "grid requires " + std::to_string(e.qubits) + " qubits; --max-qubits=" + std::to_string(budget) +
            ". Supply more clues or raise or omit --max-qubits. Circuit execution has not started.");
    return e;
}
std::size_t cell_code(const Integer &key, const Choice &c) {
    if (key < 0)
        return unlimited;
    return ((key >> c.offset) & ((Integer(1) << c.bits) - 1)).convert_to<std::size_t>();
}
bool Encoding::valid_codes(const Integer &k) const {
    return k >= 0 && (k >> qubits) == 0 && std::all_of(choices.begin(), choices.end(), [&](const auto &c) {
               return cell_code(k, c) < c.values.size();
           });
}
std::optional<Board> Encoding::decode(const Integer &k) const {
    auto board = base;
    for (const auto &c : choices) {
        auto code = cell_code(k, c);
        if (code >= c.values.size())
            return {};
        board[c.cell] = c.values[code];
    }
    return board;
}
bool Encoding::viable(const Integer &k) const {
    if (!valid_codes(k))
        return false;
    auto b = decode(k);
    return b && propagate(shape, *b, optimizations) &&
           (std::find(b->begin(), b->end(), 0) != b->end() || shape.valid(*b, clues));
}
Real Encoding::cost(const Integer &key) const {
    auto board = base;
    Real penalty = 0;
    const auto n = shape.n;
    for (const auto &c : choices) {
        auto code = cell_code(key, c);
        board[c.cell] = code < c.values.size() ? c.values[code] : 0;
        if (!board[c.cell])
            penalty += Real(6 * n * n * (n - 1) + 4);
    }
    Board counts(3 * n * (n + 1));
    std::size_t pairs = 0;
    for (std::size_t i = 0; i < board.size(); ++i)
        if (board[i])
            for (auto g : shape.groups(i)) {
                auto k = g * (n + 1) + board[i];
                pairs += counts[k]++;
            }
    return penalty + Real(4 * pairs);
}
double collision(Shape s, const Choice &a, std::size_t cell, const Board &values) {
    if (!s.peers(a.cell, cell))
        return 0;
    std::size_t overlap = 0;
    for (auto v : a.values)
        overlap += std::find(values.begin(), values.end(), v) != values.end();
    return double(overlap) / double(a.values.size() * values.size());
}
double uniform_conflict_bound(const Encoding &e) {
    double risk = 0;
    for (std::size_t i = 0; i < e.choices.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            risk += collision(e.shape, e.choices[j], e.choices[i].cell, e.choices[i].values);
    return risk;
}
Encoding Encoding::local(Shape shape, Board board, std::size_t cells, std::size_t budget,
                         std::optional<double> risk_limit, optimization::Policy policy) {
    auto ds = propagate_domains(shape, board, policy);
    if (!ds)
        throw std::invalid_argument("inconsistent DFS node");
    std::sort(ds->begin(), ds->end(), [](const auto &a, const auto &b) {
        return std::pair(a.second.size(), a.first) < std::pair(b.second.size(), b.first);
    });
    const auto first = ds->empty() ? 0 : ds->front().first;
    std::sort(ds->begin(), ds->end(), [&](const auto &a, const auto &b) {
        auto rank = [&](const auto &d) {
            return std::tuple(d.first != first, !shape.peers(first, d.first), d.second.size(), d.first);
        };
        return rank(a) < rank(b);
    });
    Encoding e{shape, board, board, {}, 0, policy};
    double risk = 0;
    for (auto &[cell, values] : *ds) {
        if (e.choices.size() == cells)
            break;
        std::size_t bits = std::bit_width(values.size() - 1);
        if (e.qubits + bits > budget) {
            if (e.choices.empty())
                throw std::invalid_argument("one cell exceeds the block qubit budget");
            if (risk_limit)
                continue;
            break;
        }
        double added = 0;
        for (const auto &a : e.choices)
            added += collision(shape, a, cell, values);
        if (risk_limit && risk + added > *risk_limit + 1e-12)
            continue;
        risk += added;
        e.choices.push_back({cell, std::move(values), e.qubits, bits});
        e.qubits += bits;
    }
    return e;
}
std::string bitstring_label(const Integer &key) {
    if (key == 0)
        return "0";
    std::string s;
    for (auto i = boost::multiprecision::msb(key) + 1; i-- > 0;)
        s += boost::multiprecision::bit_test(key, i) ? '1' : '0';
    if (s.size() > 64)
        return s.substr(0, 24) + ".." + s.substr(s.size() - 16) + " (" + std::to_string(s.size()) + " bits)";
    return s;
}
std::string candidate_grid(const Encoding &e, const Integer &key, bool color, std::size_t row,
                           std::size_t col, std::size_t max_rows, std::size_t max_cols) {
    auto board = e.base;
    std::vector<bool> invalid(board.size()), conflict(board.size());
    for (const auto &c : e.choices) {
        auto code = cell_code(key, c);
        board[c.cell] = code < c.values.size() ? c.values[code] : 0;
        invalid[c.cell] = code >= c.values.size();
    }
    std::vector<std::size_t> counts(3 * e.shape.n * (e.shape.n + 1));
    for (std::size_t i = 0; i < board.size(); ++i)
        if (board[i])
            for (auto group : e.shape.groups(i))
                ++counts[group * (e.shape.n + 1) + board[i]];
    for (std::size_t i = 0; i < board.size(); ++i)
        if (board[i])
            for (auto group : e.shape.groups(i))
                conflict[i] = conflict[i] || counts[group * (e.shape.n + 1) + board[i]] > 1;
    std::ostringstream out;
    auto width = std::to_string(e.shape.n).size();
    for (std::size_t r = row; r < e.shape.n && r - row < max_rows; ++r) {
        for (std::size_t c = col; c < e.shape.n && c - col < max_cols; ++c) {
            auto i = r * e.shape.n + c;
            auto symbol = invalid[i] ? "?" : board[i] ? std::to_string(board[i]) : ".";
            if (color)
                out << (invalid[i] || conflict[i] ? "\033[31m" : e.clues[i] == 0 ? "\033[36m" : "\033[1m");
            out << std::setw(width) << symbol;
            if (color)
                out << "\033[0m ";
            else
                out << (conflict[i] ? '!' : board[i] && !e.clues[i] ? '*' : ' ') << ' ';
        }
        out << '\n';
    }
    if (std::find(invalid.begin(), invalid.end(), true) != invalid.end())
        out << "? = unused binary code; candidate is not accepted\n";
    return out.str();
}
} // namespace carrier::demo::sudoku
