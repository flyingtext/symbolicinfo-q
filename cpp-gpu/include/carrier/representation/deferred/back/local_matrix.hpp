#pragma once
#include "carrier/representation/deferred/back/matrix-share/proxy.hpp"
namespace carrier {
// Compiler-private edits detach; public matrix access remains read-only.
class LocalMatrix final {
public:
    explicit LocalMatrix(std::vector<Number> values):storage_(std::move(values)) {}
    LocalMatrix& operator=(std::vector<Number> values) {storage_.replace(std::move(values));return *this;}
    LocalMatrix with_sharing(bool enabled) const {return LocalMatrix(storage_.with_sharing(enabled));}
    bool sharing() const noexcept {return storage_.sharing();}
    operator const std::vector<Number>&() const {return storage_.read();}
    const std::vector<Number>& values() const {return storage_.read();}
    std::size_t size() const {return storage_.read().size();}
    const Number& operator[](std::size_t i) const {return storage_.read()[i];}
    Number& operator[](std::size_t i) {return storage_.write()[i];}
    auto begin() const {return storage_.read().cbegin();}
    auto end() const {return storage_.read().cend();}
    void assign(std::size_t size,const Number& value) {storage_.assign(size,value);}
    bool operator==(const LocalMatrix& other) const {return storage_.equals(other.storage_);}
private:
    explicit LocalMatrix(optimization::MatrixStorage storage):storage_(std::move(storage)) {}
    optimization::MatrixStorage storage_;
};
}
