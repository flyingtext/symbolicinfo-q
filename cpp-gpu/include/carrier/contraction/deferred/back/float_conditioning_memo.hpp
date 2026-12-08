#pragma once
#include "carrier/common/numeric/number.hpp"
#include <vector>
#include "carrier/common/optimization/policy.hpp"
namespace carrier {
// Immutable dependency layout shared by cost estimation and native execution.
// Byte counts include numeric rows, binary exponents and validity flags.
class FloatConditioningMemo final {
public:
    struct Node {Integer dependencies=0,work=0;std::size_t cells=0;};
    struct Table {
        std::vector<std::size_t> bits;
        std::size_t slots=0;
        bool complete=false;
        bool direct_bits=true;
        std::size_t index(const Integer& assignment) const;
    };
    static FloatConditioningMemo compile(const std::vector<Node>&,std::size_t cuts,
        std::size_t workers,std::size_t bytes,optimization::Policy policy={});
    const std::vector<Table>& tables() const {return tables_;}
    const std::vector<std::size_t>& gray_order() const {return order_;}
    const Integer& estimated_work() const {return work_;}
    std::size_t bytes() const {return bytes_;}
    Integer assignment(const Integer& ordinal) const;
private:
    std::vector<Table> tables_;
    std::vector<std::size_t> order_;
    Integer work_=0;
    std::size_t bytes_=0;
    optimization::Policy optimizations_;
};
}
