#include "../../test_support.hpp"
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/numeric/exact_complex.hpp"
#include <type_traits>
#include <future>
#include <limits>

void test_number() {
    using namespace carrier;
    const auto zero=exact_decimal(Real(0));
    CHECK(zero && *zero==0 && denominator(*zero)==1);
    CHECK(Number(0) == Number(Real(0)));
    CHECK(Number(Real(0)) == Number(0));
    CHECK(Number(0) == Number(Complex{0,0}));
    CHECK(Number(0) != Number(Complex{0,1}));
    CHECK(Number(0) != Number::decimal("1e-1000"));
    Integer large = (Integer(1) << 500) + 1;
    CHECK((Number(large) + Number(7)) == Number(Integer(large + 7)));
    CHECK((Number(large) * Number(3) / Number(3)) == Number(large));
    CHECK((Number(6) / Number(3)).is_integer());
    CHECK(!(Number(1) / Number(3)).is_integer());
    auto a = Number::decimal("1.00000000000000000000000000000000000000000000000000000000000000000000000000000001");
    CHECK(a != Number(1));
    CHECK(abs((a - Number(1)).real() - Real("1e-80")) < Real("1e-98"));
    auto third = Number(1) / Number(3);
    CHECK(abs((third * Number(3)).real() - 1) < Real("1e-98"));
    Number c(Complex{Real(2), Real(3)}), d(Complex{Real(4), Real(-1)});
    CHECK(c * d == Number(Complex{Real(11), Real(10)}));
    auto recovered = (c / d) * d;
    CHECK(abs(recovered.complex().real - 2) < Real("1e-98"));
    CHECK(abs(recovered.complex().imag - 3) < Real("1e-98"));
    Integer power("1" + std::string(150, '0'));
    CHECK(Number(power) == Number::decimal("1e150"));
    CHECK(Number(Integer(power + 1)) != Number::decimal("1e150"));
    throws<std::domain_error>([] { (void)(Number(1) / Number(0)); });
    throws<std::domain_error>([] { (void)Number::decimal("nan"); });
    throws<std::domain_error>([] { (void)Number::decimal("inf"); });
    auto conversions=[] {
        std::vector<Integer> values{std::numeric_limits<std::int64_t>::min(),std::numeric_limits<std::int64_t>::max(),0};
        for(unsigned bits:{64,100,333,500,4095,4096,5000}) {
            Integer x=(Integer(1)<<bits)+123;
            values.push_back(x);values.push_back(-x);values.push_back(x+1);
        }
        for(unsigned round=0;round<3;++round) {
            for(const auto& x:values) CHECK(Number(x).real()==Real(x.str()));
            for(unsigned i=0;i<40;++i) {Integer x=(Integer(1)<<700)+i;CHECK(Number(x).real()==Real(x.str()));}
        }
    };
    auto concurrent=std::async(std::launch::async,conversions);conversions();concurrent.get();
    static_assert(std::is_same_v<Integer, boost::multiprecision::cpp_int>);
}
