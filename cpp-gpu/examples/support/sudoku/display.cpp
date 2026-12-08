#include "display.hpp"
#include <atomic>
#include <chrono>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#ifndef _WIN32
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif
namespace carrier::demo::sudoku {
using Clock = std::chrono::steady_clock;
namespace {
struct Snapshot {
    Encoding encoding;
    std::size_t iteration = 0, evaluations = 0;
    StreamStats current;
    std::optional<StreamStats> previous;
    bool exact = false;
};
std::string comparison(const Snapshot &s) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6) << "Latest completed comparison | iteration=" << s.iteration
        << " expected_cost=" << s.current.energy << " locally_viable=" << s.current.success << '\n';
    if (s.previous)
        out << "Previous iteration | expected_cost=" << s.previous->energy
            << " locally_viable=" << s.previous->success << '\n';
    out << "Weights: " << (s.exact ? "exact probability" : "shot frequency estimate")
        << "\nUnused-code weight: " << s.current.invalid * 100
        << "%\nConflicting candidate weight: " << s.current.conflict * 100
        << "% | propagation rejected: " << s.current.propagation * 100
        << "%\nbitstring                 current weight  previous top5\n";
    for (const auto &[key, p] : s.current.top) {
        out << std::setw(25) << std::left << bitstring_label(key) << ' ' << p << "        ";
        bool found = false;
        if (s.previous)
            for (const auto &old : s.previous->top)
                if (old.first == key) {
                    out << old.second;
                    found = true;
                    break;
                }
        if (!found)
            out << '-';
        out << '\n';
    }
    return out.str();
}
} // namespace
struct Display::Impl {
    Shape shape;
    Board clues, board;
    bool live, verbose;
    std::atomic<bool> enabled = false, stop = false, cancel = false;
    std::atomic<std::uint64_t> refresh;
    std::mutex mutex;
    std::thread worker;
    std::shared_ptr<const Snapshot> latest;
    std::shared_ptr<const Encoding> checking_encoding;
    std::optional<Integer> checking_key;
    std::size_t checked_total = 0, checks = 0, checks_total = 0, viable = 0, excluded = 0, reused = 0;
    std::string label = "Starting", search_status;
    std::size_t completed = 0, total = 0;
    Clock::time_point started = Clock::now(), phase_started = started, last_plain{};
    std::deque<Real> history;
#ifndef _WIN32
    termios saved{};
    bool terminal_entered = false;
#endif
    Impl(Shape shape, const Board &clues, bool live, bool interactive, bool verbose, std::uint64_t refresh)
        : shape(shape), clues(clues), board(clues), live(live), verbose(verbose), refresh(refresh) {
#ifndef _WIN32
        if (live && interactive && !verbose && Display::input_terminal() && Display::output_terminal()) {
            if (tcgetattr(STDIN_FILENO, &saved) != 0)
                throw std::runtime_error("cannot read terminal attributes");
            auto raw = saved;
            cfmakeraw(&raw);
            if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0)
                throw std::runtime_error("cannot enter raw terminal mode");
            terminal_entered = true;
            std::cout << "\033[?1049h\033[?25l" << std::flush;
            enabled = true;
            try {
                worker = std::thread([this] { run(); });
            } catch (...) {
                restore();
                throw;
            }
        }
#else
        (void)interactive;
#endif
    }
    ~Impl() { finish(); }
    void restore() {
#ifndef _WIN32
        if (terminal_entered) {
            std::cout << "\033[0m\033[?25h\033[?1049l" << std::flush;
            tcsetattr(STDIN_FILENO, TCSANOW, &saved);
            terminal_entered = false;
        }
#endif
        enabled = false;
    }
    void finish() {
        stop = true;
        if (worker.joinable())
            worker.join();
        restore();
    }
    void check_cancel() {
        if (cancel)
            throw Interrupted();
    }
    void plain(bool force = false) {
        if (!live || enabled || verbose)
            return;
        auto now = Clock::now();
        if (!force && last_plain != Clock::time_point{} &&
            now - last_plain < std::chrono::milliseconds(refresh.load()))
            return;
        last_plain = now;
        std::ostringstream out;
        out << "\033[H";
        if (latest && !latest->current.top.empty())
            out << candidate_grid(latest->encoding, latest->current.top[0].first, true);
        else
            out << board_text(board, shape.n);
        out << label << ' ' << completed << '/' << total << " | " << search_status << '\n';
        if (latest)
            out << comparison(*latest);
        out << "\033[J";
        std::cout << out.str() << std::flush;
    }
    void run() noexcept {
#ifndef _WIN32
        try {
            bool paused = false, help = false, pinned = false, dirty = true;
            std::size_t selected = 0, row = 0, col = 0;
            std::shared_ptr<const Snapshot> viewed;
            std::shared_ptr<const Encoding> check_e;
            std::optional<Integer> check_k;
            Board shown = clues;
            std::string frozen_status;
            std::vector<std::string> previous;
            Clock::time_point last{};
            winsize old_size{};
            while (!stop) {
                pollfd input{STDIN_FILENO, POLLIN, 0};
                const auto wait_ms = paused ? 50 : int(std::clamp<std::uint64_t>(refresh.load(), 1, 50));
                int ready = poll(&input, 1, wait_ms);
                if (ready > 0 && (input.revents & POLLIN)) {
                    char data[32];
                    auto count = read(STDIN_FILENO, data, sizeof(data));
                    for (ssize_t i = 0; i < count; ++i) {
                        const char c = data[i];
                        dirty = true;
                        if (c == 3) {
                            cancel = true;
                            stop = true;
                            break;
                        }
                        if (c == 'q') {
                            stop = true;
                            break;
                        }
                        if (c == '\033') {
                            // Arrow sequences can be split across reads.
                            char extra[2]{};
                            if (i + 2 < count) {
                                extra[0] = data[++i];
                                extra[1] = data[++i];
                            } else {
                                pollfd next{STDIN_FILENO, POLLIN, 0};
                                if (poll(&next, 1, 20) > 0) {
                                    auto ignored = read(STDIN_FILENO, extra, 2);
                                    (void)ignored;
                                }
                            }
                            if (extra[0] == '[') {
                                if (extra[1] == 'A' && row)
                                    --row;
                                if (extra[1] == 'B')
                                    row = std::min(row + 1, shape.n - 1);
                                if (extra[1] == 'D' && col)
                                    --col;
                                if (extra[1] == 'C')
                                    col = std::min(col + 1, shape.n - 1);
                            } else {
                                stop = true;
                                break;
                            }
                        } else if (c == ' ')
                            paused = !paused;
                        else if (c == 'r') {
                            paused = false;
                            pinned = false;
                        } else if (c == 'c')
                            pinned = false;
                        else if (c == 'h' || c == '?')
                            help = !help;
                        else if (c >= '1' && c <= '5') {
                            selected = c - '1';
                            pinned = true;
                        } else if (c == '\t') {
                            selected = (selected + 1) %
                                       std::max<std::size_t>(1, viewed ? viewed->current.top.size() : 0);
                            pinned = true;
                        } else if (c == '+' || c == '=')
                            refresh = std::max<std::uint64_t>(100, refresh.load() / 2);
                        else if (c == '-')
                            refresh = std::min<std::uint64_t>(
                                60000, refresh.load() > 30000 ? 60000 : refresh.load() * 2);
                    }
                }
                auto now = Clock::now();
                if (!dirty && (paused || now - last < std::chrono::milliseconds(refresh.load())))
                    continue;
                if (dirty && now - last < std::chrono::milliseconds(50))
                    continue;
                std::string status;
                std::size_t done, all, inspected, accepted, repeated, rejected;
                std::deque<Real> history_copy;
                {
                    std::lock_guard lock(mutex);
                    if (!paused) {
                        viewed = latest;
                        check_e = checking_encoding;
                        check_k = checking_key;
                        shown = board;
                        frozen_status = search_status;
                    }
                    std::ostringstream out;
                    out << label << ' ' << completed << '/' << total << " | phase " << std::fixed
                        << std::setprecision(1) << std::chrono::duration<double>(now - phase_started).count()
                        << "s | total " << std::chrono::duration<double>(now - started).count() << "s";
                    status = out.str();
                    done = checks;
                    all = checks_total;
                    inspected = checked_total;
                    accepted = viable;
                    repeated = reused;
                    rejected = excluded;
                    history_copy = history;
                }
                winsize size{};
                if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) != 0 || size.ws_col == 0) {
                    size.ws_col = 100;
                    size.ws_row = 35;
                }
                if (size.ws_col != old_size.ws_col || size.ws_row != old_size.ws_row) {
                    previous.clear();
                    old_size = size;
                    std::cout << "\033[2J";
                }
                std::ostringstream screen;
                screen << "Carrier Sudoku | " << shape.n << 'x' << shape.n << " boxes " << shape.rows << 'x'
                       << shape.cols << (paused ? " [DISPLAY FROZEN]" : " [LIVE]")
                       << " refresh=" << refresh.load() << "ms\n"
                       << status << '\n'
                       << frozen_status << '\n';
                selected = std::min(
                    selected, viewed && !viewed->current.top.empty() ? viewed->current.top.size() - 1 : 0);
                const auto max_rows = std::max<int>(1, int(size.ws_row) - 18),
                           max_cols = std::max<int>(1, (int(size.ws_col) - 1) /
                                                           int(std::to_string(shape.n).size() + 1));
                if (!pinned && check_e && check_k) {
                    screen << "Checking candidate " << bitstring_label(*check_k) << " (" << done << '/' << all
                           << ")\n"
                           << candidate_grid(*check_e, *check_k, true, row, col, max_rows, max_cols);
                } else if (viewed && !viewed->current.top.empty()) {
                    screen << "Candidate " << selected + 1
                           << " key=" << bitstring_label(viewed->current.top[selected].first) << '\n'
                           << candidate_grid(viewed->encoding, viewed->current.top[selected].first, true, row,
                                             col, max_rows, max_cols);
                } else {
                    Encoding e{shape, clues, shown, {}, 0};
                    screen << candidate_grid(e, 0, true, row, col, max_rows, max_cols);
                }
                screen << "Fixed / cyan: estimates / red: conflict / ?: invalid code | pan " << row << ','
                       << col << '\n';
                if (viewed)
                    screen << comparison(*viewed);
                screen << "Checks=" << inspected << " viable=" << accepted << " excluded=" << rejected
                       << " reused=" << repeated << " | energy history: ";
                if (!history_copy.empty()) {
                    auto [low, high] = std::minmax_element(history_copy.begin(), history_copy.end());
                    const std::string chars = " .:-=+*#%@";
                    for (auto v : history_copy) {
                        auto index = *high > *low
                                         ? std::size_t((v - *low) / (*high - *low) * Real(chars.size() - 1))
                                         : 0;
                        screen << chars[std::min(index, chars.size() - 1)];
                    }
                }
                screen << '\n';
                screen << "1-5/Tab candidates | Space freeze | r latest | arrows pan | +/- refresh | h help "
                          "| q close\n";
                if (help)
                    screen << "Only the display freezes. q/Esc closes dashboard; computation continues. "
                              "Ctrl-C interrupts.\nWeights are per angle setting. Classical checks reject "
                              "conflicts; finite proposals do not prove unsatisfiability.\n";
                std::vector<std::string> lines;
                std::istringstream input_lines(screen.str());
                std::string line;
                while (lines.size() < size.ws_row && std::getline(input_lines, line)) {
                    std::string clipped;
                    std::size_t width = 0;
                    bool escape = false;
                    for (char ch : line) {
                        if (ch == '\033')
                            escape = true;
                        if (width >= std::size_t(size.ws_col - 1) && !escape)
                            break;
                        clipped += ch;
                        if (escape) {
                            if (ch == 'm')
                                escape = false;
                        } else
                            ++width;
                    }
                    lines.push_back(clipped + "\033[0m");
                }
                std::ostringstream output;
                for (std::size_t i = 0; i < std::max(lines.size(), previous.size()); ++i) {
                    const auto text = i < lines.size() ? lines[i] : std::string{};
                    if (i >= previous.size() || text != previous[i])
                        output << "\033[" << i + 1 << ";1H" << text << "\033[K";
                }
                std::cout << output.str() << std::flush;
                previous = std::move(lines);
                last = now;
                dirty = false;
            }
        } catch (...) {
            cancel = true;
        }
        restore();
#endif
    }
};
Display::Display(Shape s, const Board &b, bool live, bool interactive, bool verbose, std::uint64_t refresh)
    : impl_(std::make_unique<Impl>(s, b, live, interactive, verbose, refresh)) {}
Display::~Display() = default;
bool Display::active() const { return impl_->enabled; }
void Display::phase(const std::string &label, std::size_t done, std::size_t total) {
    auto &p = *impl_;
    p.check_cancel();
    std::lock_guard lock(p.mutex);
    if (p.label != label)
        p.phase_started = Clock::now();
    p.label = label;
    p.completed = done;
    p.total = total;
    p.plain();
}
void Display::preparing(const Encoding &e) {
    auto &p = *impl_;
    p.check_cancel();
    std::lock_guard lock(p.mutex);
    p.checking_encoding = std::make_shared<Encoding>(e);
    p.checking_key.reset();
    p.board = e.base;
    p.label = "Preparing circuit";
    p.phase_started = Clock::now();
    p.plain();
}
void Display::checking(const Integer &key, std::size_t done, std::size_t total) {
    auto &p = *impl_;
    p.check_cancel();
    std::lock_guard lock(p.mutex);
    p.checking_key = key;
    p.checks = done;
    p.checks_total = total;
}
void Display::checked(bool viable, bool excluded, bool reused) {
    auto &p = *impl_;
    std::lock_guard lock(p.mutex);
    ++p.checked_total;
    ++p.checks;
    p.viable += viable;
    p.excluded += excluded;
    p.reused += reused;
}
void Display::publish(const Encoding &e, std::size_t iteration, std::size_t evaluations,
                      const StreamStats &stats, const std::optional<StreamStats> &previous, bool exact) {
    auto current = stats;
    current.candidates.clear();
    auto old = previous;
    if (old)
        old->candidates.clear();
    auto snapshot = std::make_shared<Snapshot>(
        Snapshot{e, iteration, evaluations, std::move(current), std::move(old), exact});
    auto &p = *impl_;
    p.check_cancel();
    std::lock_guard lock(p.mutex);
    p.latest = std::move(snapshot);
    p.history.push_back(stats.energy);
    if (p.history.size() > 40)
        p.history.pop_front();
    p.plain();
}
void Display::search(const std::string &event, const Board &board, std::size_t depth,
                     const SearchStats &stats) {
    auto &p = *impl_;
    p.check_cancel();
    std::lock_guard lock(p.mutex);
    p.board = board;
    std::ostringstream s;
    s << "Block QAOA + DFS | " << event << " depth=" << depth << " nodes=" << stats.nodes
      << " backtracks=" << stats.backtracks;
    p.search_status = s.str();
    p.plain();
}
void Display::finish() {
    auto &p = *impl_;
    p.finish();
    p.check_cancel();
    std::lock_guard lock(p.mutex);
    if (p.live && p.latest) {
        if (!p.verbose)
            std::cout << comparison(*p.latest) << std::flush;
    }
}
bool Display::output_terminal() {
#ifndef _WIN32
    return isatty(STDOUT_FILENO);
#else
    return false;
#endif
}
bool Display::input_terminal() {
#ifndef _WIN32
    return isatty(STDIN_FILENO);
#else
    return false;
#endif
}
} // namespace carrier::demo::sudoku
