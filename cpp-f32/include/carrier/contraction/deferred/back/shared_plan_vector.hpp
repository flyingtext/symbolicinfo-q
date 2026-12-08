#pragma once
#include <memory>
#include <vector>
#include <utility>
namespace carrier::detail {
// Immutable plan copies share topology. Only compiler-private writes detach.
template<class T> class SharedPlanVector {
    std::shared_ptr<std::vector<T>> data_=std::make_shared<std::vector<T>>();
    auto& write(){if(data_.use_count() != 1)data_=std::make_shared<std::vector<T>>(*data_);return *data_;}
public:
    using value_type=T;
    using const_iterator=typename std::vector<T>::const_iterator;
    operator const std::vector<T>&() const{return *data_;}
    std::size_t size() const{return data_->size();}
    bool empty() const{return data_->empty();}
    const T& operator[](std::size_t i)const{return (*data_)[i];}
    const T& at(std::size_t i)const{return data_->at(i);}
    auto begin()const{return data_->cbegin();}auto end()const{return data_->cend();}
    auto& mutable_values(){return write();}
    const T& front()const{return data_->front();}const T& back()const{return data_->back();}
    const T* data()const{return data_->data();}
    void resize(std::size_t n){write().resize(n);}
    void reserve(std::size_t n){write().reserve(n);}
    void clear(){write().clear();}
    template<class U>void push_back(U&& value){write().push_back(std::forward<U>(value));}
    template<class I>void assign(I a,I z){write().assign(a,z);}
    SharedPlanVector& operator=(std::vector<T> value){data_=std::make_shared<std::vector<T>>(std::move(value));return *this;}
};
}
