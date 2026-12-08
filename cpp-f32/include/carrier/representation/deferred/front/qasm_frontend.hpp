#pragma once
#include "carrier/common/numeric/exact_complex.hpp"
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace carrier {
// OpenQASM 2.0 / 3 (static subset) front end. It recognizes the committed source
// text and lowers it to GateLibrary primitives; user `gate` macros are expanded
// down to native names. Execution belongs to the session and the back end.
enum class QasmLogLevel { error = 0, warn = 1, info = 2, debug = 3, trace = 4 };
std::string_view qasm_log_level_name(QasmLogLevel);
std::optional<QasmLogLevel> parse_qasm_log_level(std::string_view);

struct QasmSourceLocation {
    std::string file;
    std::size_t line = 0, column = 0;
    std::string str() const;
};

class QasmError final : public std::runtime_error {
public:
    QasmError(QasmSourceLocation where, const std::string& message);
    const QasmSourceLocation& where() const noexcept { return where_; }
private:
    QasmSourceLocation where_;
};

struct QasmRegister {
    std::string name;
    std::size_t offset = 0, size = 0;
};

// One native GateLibrary primitive with absolute qubit indices.
struct QasmGateCall {
    std::string name;
    std::vector<Integer> qubits;
    std::vector<Real> parameters;
    QasmSourceLocation where;
    std::string origin; // macro chain, e.g. "bell>h"; empty for top-level calls
    std::optional<Rational> pi_parameter; // exact multiple of pi for a unary angle
};

struct QasmMeasurement {
    std::size_t qubit = 0, clbit = 0;
    QasmSourceLocation where;
};

struct QasmStatistics {
    std::size_t bytes = 0, lines = 0, tokens = 0, statements = 0, files = 0;
    std::size_t gate_definitions = 0, opaque_definitions = 0;
    std::size_t top_level_calls = 0, macro_expansions = 0, max_expansion_depth = 0;
    std::size_t barriers = 0, resets_elided = 0, identities_dropped = 0;
    // Gate time slots of the source circuit: every QASM gate application (after
    // register broadcast; a user-defined gate counts as one gate, identities
    // included) occupies its qubits for one slot and is scheduled as early as
    // possible. Barriers and measurements take no slot. layer_widths[t] = gates in slot t.
    std::size_t gate_layers = 0;
    std::vector<std::size_t> layer_widths;
    std::map<std::string, std::size_t> native_histogram; // lowered primitive counts
    std::map<std::string, std::size_t> macro_histogram;  // user gate invocations
};

struct QasmProgram {
    std::string version;
    std::vector<QasmRegister> quantum, classical;
    std::size_t qubits = 0, clbits = 0;
    std::vector<QasmGateCall> gates;
    std::vector<QasmMeasurement> measurements; // terminal measurements only
    bool implicit_measurement = false;          // no measure statement: all qubits read out
    QasmStatistics statistics;

    std::string qubit_name(std::size_t qubit) const;
    std::string clbit_name(std::size_t clbit) const;
    // Per-qubit greedy layering of the lowered primitives.
    std::size_t depth() const;
};

struct QasmFrontendOptions {
    QasmLogLevel verbosity = QasmLogLevel::info;
    std::function<void(QasmLogLevel, const std::string&)> log;
    // A user `gate` definition whose name and signature match a native primitive
    // is replaced by the native primitive (qelib1.inc copies, for example).
    bool prefer_native = true;
    bool drop_identity = true;
    std::vector<std::filesystem::path> include_paths;
    std::size_t max_expansion_depth = 64;
};

class QasmFrontend final {
public:
    explicit QasmFrontend(QasmFrontendOptions options = {});
    QasmProgram parse(std::string_view source, std::string file = "<input>") const;
    QasmProgram parse_file(const std::filesystem::path& path) const;
private:
    QasmFrontendOptions options_;
};
} // namespace carrier
