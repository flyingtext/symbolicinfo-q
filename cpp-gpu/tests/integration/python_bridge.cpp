#include "carrier/representation/deferred/middle/carrier_map.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    using namespace carrier;
    try {
        Layout layout;
        std::cin >> layout.key_bits >> layout.component_bits >> layout.components >> layout.key_lower;
        CarrierMap map(layout);
        std::string command;
        while (std::cin >> command) {
            Integer a, b, c;
            if (command == "set") { std::cin >> a >> b; map.set(a, Number(b)); }
            else if (command == "erase") { std::cin >> a; map.erase(a); }
            else if (command == "flip") { std::cin >> a >> b; map.flip(a, b); }
            else if (command == "swap") { std::cin >> a >> b >> c; map.swap(a, b, c); }
            else if (command == "base") { std::cin >> a; map.set_base(Number(a)); }
            else if (command == "flush") map.flush();
            else if (command == "index") map.index();
            else if (command == "compact") map.compact();
            else if (command == "compile") map = map.compile();
            else if (command == "clearops") map.clear_operations();
            else if (command == "mod") {
                std::string kind, operation; std::cin >> kind >> a >> b >> operation >> c;
                auto predicate = Predicate::every();
                if (kind == "par") predicate = Predicate::parity(a, b != 0);
                else if (kind == "sub") predicate = Predicate::subcube(a, b);
                else if (kind == "rng") predicate = Predicate::between(a, b);
                else if (kind == "mod") predicate = Predicate::modulo(a, b);
                else if (kind != "all") throw std::runtime_error("invalid predicate");
                auto op = operation == "+" ? Arithmetic::add : operation == "-" ? Arithmetic::subtract : Arithmetic::multiply;
                map.modulate(predicate, Number(c), op);
            } else if (command == "get") {
                std::cin >> a;
                auto value = map.get(a);
                std::cout << "get " << a << ' ' << (value ? value->str() : "missing") << '\n';
            } else if (command == "dump") {
                std::map<Integer, Number> sorted;
                for (const auto& item : map.items()) sorted.insert(item);
                for (const auto& [key, value] : sorted) std::cout << "item " << key << ' ' << value.str() << '\n';
                std::cout << "payload " << map.payload() << '\n';
            } else throw std::runtime_error("unknown bridge command");
        }
        if (!std::cin.eof()) throw std::runtime_error("invalid bridge input");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
