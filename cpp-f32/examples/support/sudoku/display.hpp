#pragma once
#include "stats.hpp"
#include <memory>
namespace carrier::demo::sudoku {
struct Interrupted : std::runtime_error {
    Interrupted() : std::runtime_error("interrupted") {}
};
// Worker-owned terminal, bounded immutable snapshots, independent display clock.
class Display {
  public:
    Display(Shape, const Board &, bool live, bool interactive, bool verbose, std::uint64_t refresh_ms);
    ~Display();
    Display(const Display &) = delete;
    void phase(const std::string &, std::size_t completed = 0, std::size_t total = 0);
    void preparing(const Encoding &);
    void checking(const Integer &, std::size_t completed, std::size_t total);
    void checked(bool viable, bool excluded, bool reused);
    void publish(const Encoding &, std::size_t iteration, std::size_t evaluations, const StreamStats &,
                 const std::optional<StreamStats> &previous, bool exact);
    void search(const std::string &, const Board &, std::size_t depth, const SearchStats &);
    bool active() const;
    void finish();
    static bool output_terminal();
    static bool input_terminal();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace carrier::demo::sudoku
