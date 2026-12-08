#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <iostream>

int main() {
    using namespace carrier;
    try {
        DynamicsParameters parameters;
        Real phase; Integer tag;
        std::cin >> parameters.period >> parameters.beta >> parameters.gamma >> parameters.total >> parameters.ground;
        for (auto& gain : parameters.gain) std::cin >> gain;
        std::cin >> phase >> tag;
        auto session = Carrier(parameters, CarrierMap{}, phase, Number(tag)).session();
        std::string command;
        while (std::cin >> command) {
            if (command == "step") {
                Integer cycles, iterative; std::cin >> cycles >> iterative; session.step(cycles, iterative != 0);
            } else if (command == "write") { Real value; std::cin >> value; session.write(value); }
            else if (command == "tag") { Integer value; std::cin >> value; session.tag(Number(value)); }
            else if (command == "add") { Integer value; std::cin >> value; session.write_register(Number(value)); }
            else if (command == "dump") {
                auto plan = session.compile(); const auto& dynamics = plan.dynamics();
                std::cout << dynamics.cycles() << '\n' << dynamics.phase_raw().str(90, std::ios_base::scientific)
                    << '\n' << dynamics.read().str(90, std::ios_base::scientific) << '\n' << dynamics.tag().str() << '\n';
                auto inv = dynamics.invariants();
                std::cout << inv.first.str(90, std::ios_base::scientific) << '\n'
                    << inv.second.str(90, std::ios_base::scientific) << '\n';
                for (const auto& value : dynamics.state()) std::cout << value.str() << '\n';
            } else if (command == "close") {
                CloseOptions options; options.graceful = true;
                std::cin >> options.gamma >> options.floor >> options.max_cycles;
                auto closed = session.close(options).compile();
                std::cout << "closed " << closed.dynamics().close_cycles() << '\n';
            } else throw std::invalid_argument("unknown dynamics command");
        }
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
