#include "../../src/contraction/individual/back/cpu-product-table/strategy.hpp"
#include <iostream>
using namespace carrier;
int main(){try{
 for(unsigned width:{0,1,7,8,9,12}) for(bool zeros:{false,true}) {
  std::vector<std::array<Complex,2>> input(width);
  for(unsigned q=0;q<width;++q) input[q]={Complex{Real(0.5),Real(0.25)},Complex{Real(-0.25),Real(0.5)}};
  if(zeros && width) input[width-1][1]={0,0};
  for(bool owner:{false,true})for(bool enabled:{false,true}) {
   auto values=optimization::product_boundary(optimization::Policy{}.with("0144",enabled).with("0168",owner)).execute(input);
   if(values.size()!=(std::size_t(1)<<width))throw std::runtime_error("size");
   for(std::size_t key=0;key<values.size();++key) {
    Number expected=1;
    for(unsigned q=0;q<width;++q)expected=expected*Number(input[q][(key>>q)&1]);
    auto delta=(Number(values[key])-expected).complex();using std::abs;
    if(abs(delta.real)+abs(delta.imag)>Real(64)*std::numeric_limits<Real>::epsilon())throw std::runtime_error("product mismatch");
   }
  }
 }
 std::cout<<"product table: ON/OFF widths 0/1/7/8/9/12, complex and zero boundaries passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
