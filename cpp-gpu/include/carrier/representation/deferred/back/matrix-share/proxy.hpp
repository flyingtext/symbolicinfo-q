#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/numeric/number.hpp"
#include <memory>
#include <vector>
namespace carrier::optimization {
// Copy policy belongs to this immutable coefficient snapshot, not global state.
class MatrixStorage final : public StageAction<Semantic::deferred, Engine::representation> {
    using Values = std::vector<Number>;
    std::shared_ptr<Values> values_;
    bool sharing_;
public:
    explicit MatrixStorage(Values values, bool sharing = true)
        : values_(std::make_shared<Values>(std::move(values))), sharing_(sharing) {}
    MatrixStorage(const MatrixStorage& other)
        : values_(other.sharing_ ? other.values_ : std::make_shared<Values>(*other.values_)),
          sharing_(other.sharing_) {}
    MatrixStorage& operator=(const MatrixStorage& other) {
        if (this != &other) {
            auto next = other.sharing_ ? other.values_ : std::make_shared<Values>(*other.values_);
            values_ = std::move(next); sharing_ = other.sharing_;
        }
        return *this;
    }
    MatrixStorage(MatrixStorage&&) noexcept = default;
    MatrixStorage& operator=(MatrixStorage&&) noexcept = default;
    MatrixStorage with_sharing(bool enabled) const {
        // Changing policy creates a new owner; switching OFF never aliases storage.
        if (!enabled) return MatrixStorage(*values_, false);
        auto result = MatrixStorage(*this); result.sharing_ = true; return result;
    }
    bool sharing() const noexcept { return sharing_; }
    const Values& read() const { return *values_; }
    Values& write() {
        if (values_.use_count() != 1) values_ = std::make_shared<Values>(*values_);
        return *values_;
    }
    void replace(Values values) { values_ = std::make_shared<Values>(std::move(values)); }
    void assign(std::size_t size, const Number& value) { values_ = std::make_shared<Values>(size,value); }
    bool equals(const MatrixStorage& other) const { return values_ == other.values_ || *values_ == *other.values_; }
};
}
