#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <functional>
namespace carrier::optimization {
template<class Signature,class Body> class SudokuRecursion;
template<class R,class... Args,class Body>
class SudokuRecursion<R(Args...),Body> final : public StageAction<Semantic::deferred,Engine::contraction> {
    Body& body_;
    std::function<R(Args...)> indirect_;
public:
    SudokuRecursion(bool direct,Body& body):body_(body) {
        if(!direct)indirect_=[this](Args... args)->R {
            auto recurse=[this](auto&&,Args... nested)->R{return indirect_(nested...);};
            return body_(recurse,args...);
        };
    }
    SudokuRecursion(const SudokuRecursion&)=delete;
    SudokuRecursion& operator=(const SudokuRecursion&)=delete;
    R operator()(Args... args) {
        if(indirect_)return indirect_(args...);
        return body_(body_,args...);
    }
};
}
