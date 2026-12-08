#include "carrier/common/execution/progress.hpp"
#include <sstream>
#include <stdexcept>
#include <thread>
int main() {
    std::ostringstream output;auto* previous=std::cerr.rdbuf(output.rdbuf());
    {
        carrier::ProgressScope silent("silent");
        carrier::ProgressReporter report;
        carrier::ProgressScope hidden_scope("hidden",0,false);
        carrier::ProgressScope work("work",2);
        std::thread first([&]{work.completed();}),second([&]{work.completed();});
        first.join();second.join();
        {
            const std::string total="340282366920938463463374607431768211456";
            carrier::ProgressScope assignments("assignments",0,true,"cut assignments",total);
            auto complete=[&] {
                carrier::ProgressScope::Batch batch(assignments);
                batch.completed();
                batch.completed();
                batch.flush();
            };
            std::thread left(complete),right(complete);
            left.join();right.join();
        }

        {carrier::ProgressReporter disabled(false);carrier::ProgressScope hidden("hidden");}
        try {carrier::ProgressScope failure("failure");throw std::runtime_error("expected");}catch(const std::runtime_error&){}
    }
    {carrier::ProgressScope silent("after");}
    std::cerr.rdbuf(previous);
    const auto log=output.str();
    std::ostringstream timing;
    carrier::progress_detail::write_eta(timing,10,2,8);
    carrier::progress_detail::write_eta(timing,10,0,10);
    carrier::progress_detail::write_eta(timing,10,10,0);
    if(timing.str()!=" eta_s=40 eta_s=unknown eta_s=0" ||
       log.find("progress=0/340282366920938463463374607431768211456 eta_s=unknown")==std::string::npos ||
       log.find("progress=4/340282366920938463463374607431768211456 eta_s=")==std::string::npos)return 1;
    if(log.find("stage=silent")!=std::string::npos || log.find("stage=hidden")!=std::string::npos || log.find("stage=after")!=std::string::npos ||
       log.find("stage=work status=start")==std::string::npos || log.find("stage=work status=done")==std::string::npos ||
       log.find("completed=2 total=2")==std::string::npos || log.find("stage=failure status=failed")==std::string::npos ||
       log.find("status=running")!=std::string::npos)return 1;
}
