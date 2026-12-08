#include "sudoku/display.hpp"
#include <chrono>
#include <iostream>
#include <thread>
using namespace carrier::demo::sudoku;
int main() {
    try {
        auto shape=Shape::make(4);auto clues=generate(shape,42,8).second;
        auto e=Encoding::whole(shape,clues);Display display(shape,clues,true,true,false,100);
        display.preparing(e);StreamStats stats;stats.energy=4;stats.top={{0,0.4f},{1,0.3f},{2,0.2f},{3,0.1f}};
        for(std::size_t i=0;i<500;++i) {
            display.phase("probe computation",i,500);display.publish(e,i,i,stats,{},false);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        display.finish();std::cout<<"display_probe_completed=500\n";return 0;
    }catch(const Interrupted&) {return 130;}
}
