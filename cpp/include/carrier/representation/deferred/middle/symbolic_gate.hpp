#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/middle/symbolic_real.hpp"
namespace carrier {
// Bounded exact local algebra: polynomial radical coefficients times exp(i phase).
class SymbolicGateScalar final {
public:
    struct Coefficient {
        SymbolicReal real,imag;
        bool operator==(const Coefficient&) const = default;
    };
    using Terms=std::map<SymbolicReal::Polynomial,Coefficient>;
    SymbolicGateScalar()=default;
    explicit SymbolicGateScalar(Rational real,Rational imag=0);
    static SymbolicGateScalar radical(SymbolicReal);
    static SymbolicGateScalar phase(SymbolicReal,optimization::Policy policy = {});
    static SymbolicGateScalar sum(SymbolicGateScalar,const SymbolicGateScalar&,optimization::Policy policy = {});
    static SymbolicGateScalar product(const SymbolicGateScalar&,const SymbolicGateScalar&,optimization::Policy policy = {});
    SymbolicGateScalar conjugated(optimization::Policy policy = {}) const;
    Number number(optimization::Policy policy = {}) const;
    bool zero() const {return terms_.empty();}
    bool operator==(const SymbolicGateScalar&) const = default;
    friend SymbolicGateScalar operator+(SymbolicGateScalar,const SymbolicGateScalar&);
    friend SymbolicGateScalar operator*(const SymbolicGateScalar&,const SymbolicGateScalar&);
private:
    Terms terms_;
    void add(SymbolicReal,Coefficient,optimization::Policy policy = {});
};
class SymbolicGateMatrix final {
public:
    std::vector<SymbolicGateScalar> cells;
    static std::shared_ptr<const SymbolicGateMatrix> simple(const std::vector<Number>&);
    static std::shared_ptr<const SymbolicGateMatrix> multiply(const SymbolicGateMatrix&,const SymbolicGateMatrix&,optimization::Policy policy = {});
    std::shared_ptr<const SymbolicGateMatrix> adjoint(optimization::Policy policy = {}) const;
    std::vector<Number> numbers(optimization::Policy policy = {}) const;
};
}
