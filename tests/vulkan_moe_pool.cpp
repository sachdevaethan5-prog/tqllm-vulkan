#include "cpu_moe.hpp"

#include <array>
#include <chrono>
#include <thread>

int main() {
    std::array<int, 4> visits{};
    tqllm::cpu::SpinPool workers(static_cast<int>(visits.size()), {}, 0);
    for (int round = 0; round < 8; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        workers.run([&](int worker) { ++visits[worker]; });
    }
    // The destructor must also wake and join workers when there is no pending job.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (int count : visits) if (count != 8) return 1;
}
