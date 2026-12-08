#include "../../test_support.hpp"
#include "carrier/common/numeric/number.hpp"
#include <type_traits>
#include "carrier/common/numeric/exact_complex.hpp"
#include <bit>
#include <random>
#include <algorithm>

void test_number() {
    using namespace carrier;
    CHECK(Number(0) == Number(Real(0)));
    CHECK(Number(Real(0)) == Number(0));
    CHECK(Number(0) == Number(Complex{0,0}));
    CHECK(Number(0) != Number(Complex{0,1}));
    CHECK(Number(0) == Number::decimal("1e-1000"));
    CHECK(Number(std::numeric_limits<Real>::denorm_min()) != Number(0));
    Integer large = (Integer(1) << 500) + 1;
    CHECK((Number(large) + Number(7)) == Number(Integer(large + 7)));
    CHECK((Number(large) * Number(3) / Number(3)) == Number(large));
    CHECK((Number(6) / Number(3)).is_integer());
    CHECK(!(Number(1) / Number(3)).is_integer());
    auto a = Number::decimal("1.00000011920928955078125");
    CHECK(a != Number(1));
    CHECK((a - Number(1)).real() == std::numeric_limits<Real>::epsilon());
    auto third = Number(1) / Number(3);
    CHECK(abs((third * Number(3)).real() - 1) < 2e-5f);
    Number c(Complex{Real(2), Real(3)}), d(Complex{Real(4), Real(-1)});
    CHECK(c * d == Number(Complex{Real(11), Real(10)}));
    auto recovered = (c / d) * d;
    CHECK(abs(recovered.complex().real - 2) < 2e-5f);
    CHECK(abs(recovered.complex().imag - 3) < 2e-5f);
    Integer power=Integer(1)<<100;
    CHECK(Number(power) == Number(std::ldexp(1.0f,100)));
    CHECK(Number(Integer(power + 1)) != Number(std::ldexp(1.0f,100)));
    throws<std::domain_error>([] { (void)(Number(1) / Number(0)); });
    throws<std::domain_error>([] { (void)Number::decimal("nan"); });
    throws<std::domain_error>([] { (void)Number::decimal("inf"); });
    throws<std::domain_error>([] { (void)Number::decimal("1e150"); });
    throws<std::domain_error>([] { (void)Number(Integer(1)<<600).real(); });
    CHECK(Number::decimal("0.1").real()==0.1f);
    CHECK(parse_real(format_real(std::numeric_limits<Real>::denorm_min()))==std::numeric_limits<Real>::denorm_min());
    throws<std::invalid_argument>([] { (void)Number::decimal("1x"); });
    Number tiny(Complex{1e-30f,1e-30f}),huge(Complex{1e30f,1e30f});
    CHECK(tiny/tiny==Number(1)); CHECK(huge/huge==Number(1));
    CHECK((Number(Integer(1)<<600)/Number(Integer(3)<<600)).real()==1.0f/3.0f);
    // Structural identities must not pick up a runtime complex-division phase.
    for(int exponent:{-149,-140,-126,-100,-20,0,20,100,127}) {
        const Real scale=std::scalbn(1.25f,exponent);
        const Number z(Complex{scale,-scale});
        CHECK(z/z==Number(1));CHECK(z/(-z)==Number(-1));
    }
    const Real maximum=std::numeric_limits<Real>::max();
    const Real minimum=std::numeric_limits<Real>::denorm_min();
    CHECK(Number(Complex{maximum,maximum})/Number(Complex{1,1})==Number(maximum));
    CHECK(Number(Complex{maximum,maximum})/Number(Complex{1,-1})==Number(Complex{0,maximum}));
    CHECK(Number(Complex{maximum,minimum})/Number(Complex{1,0})==Number(Complex{maximum,minimum}));
    CHECK(Number(Complex{maximum,minimum})/Number(Complex{0,1})==Number(Complex{minimum,-maximum}));
    CHECK(Number(Complex{minimum,minimum})/Number(Complex{minimum,-minimum})==Number(Complex{0,1}));
    CHECK(Number(Complex{0,0})/tiny==Number(0));
    const auto signed_zero=(Number(Complex{0,-0.0f})/Number(Complex{-1,0})).complex();
    CHECK(std::signbit(signed_zero.real));CHECK(!std::signbit(signed_zero.imag));
    throws<std::domain_error>([&]{(void)(huge/Number(Complex{0,0}));});
    throws<std::domain_error>([&]{(void)(Number(Complex{maximum,maximum})/Number(Complex{minimum,minimum}));});

    // Independent exact-rational oracle across binary32's entire exponent range.
    // No double arithmetic or relaxed identity assertions in these regressions.
    std::mt19937 rng(73019);
    auto finite_random=[&] {
        for(;;) {
            const Real value=std::bit_cast<Real>(static_cast<std::uint32_t>(rng()));
            if(std::isfinite(value)) return value;
        }
    };
    for(int sample=0;sample<1200;++sample) {
        const Complex x{finite_random(),finite_random()},y{finite_random(),finite_random()};
        if(y.real==0 && y.imag==0) continue;
        const Rational ar=*exact_decimal(x.real),ai=*exact_decimal(x.imag);
        const Rational br=*exact_decimal(y.real),bi=*exact_decimal(y.imag);
        const Rational denominator=br*br+bi*bi;
        const Real expected_real=decimal_value((ar*br+ai*bi)/denominator);
        const Real expected_imag=decimal_value((ai*br-ar*bi)/denominator);
        if(!std::isfinite(expected_real) || !std::isfinite(expected_imag)) {
            throws<std::domain_error>([&]{(void)(Number(x)/Number(y));});
            continue;
        }
        const auto actual=(Number(x)/Number(y)).complex();
        const Real tolerance=8*std::numeric_limits<Real>::epsilon()
            *std::max(abs(expected_real),abs(expected_imag))+4*minimum;
        CHECK(abs(actual.real-expected_real)<=tolerance);
        CHECK(abs(actual.imag-expected_imag)<=tolerance);
    }
    static_assert(std::is_same_v<Real,float>);
    static_assert(std::is_same_v<Integer, boost::multiprecision::cpp_int>);
}
