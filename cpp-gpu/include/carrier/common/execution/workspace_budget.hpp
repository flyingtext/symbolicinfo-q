#pragma once
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
#include <optional>
#include <utility>
namespace carrier {
// Numeric workspace allowance, not a whole-process RSS guarantee.
class WorkspaceBudget final {
public:
    // Nonblocking admission: a pool worker must never wait for memory held by
    // an owner which itself waits for that pool. Returned result storage and
    // immutable compiled tables are outside this numeric-scratch accounting.
    class Reservation {
        friend class WorkspaceBudget;
        std::size_t bytes_=0;
        bool tracked_=false;
        Reservation(std::size_t bytes,bool tracked):bytes_(bytes),tracked_(tracked){}
        void release() noexcept;
    public:
        Reservation()=default;
        Reservation(const Reservation&)=delete;
        Reservation& operator=(const Reservation&)=delete;
        Reservation(Reservation&& other) noexcept:bytes_(std::exchange(other.bytes_,0)),tracked_(other.tracked_){}
        Reservation& operator=(Reservation&& other) noexcept {
            if(this!=&other){release();bytes_=std::exchange(other.bytes_,0);tracked_=other.tracked_;}return *this;
        }
        ~Reservation(){release();}
        std::size_t bytes() const {return bytes_;}
        explicit operator bool() const {return bytes_!=0;}
    };
    static Reservation try_reserve(std::size_t desired,std::size_t minimum,const optimization::Policy& policy={});
    static std::size_t reserved_bytes();
    static std::optional<std::size_t> available();
    static std::size_t automatic(const optimization::Policy& policy = {});
};
}
