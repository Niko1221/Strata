#include "../../src/nemochonk/ncx/ncx_pp4_queue.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

// The same one-thread FIFO executor semantics as NCX SplitWorker.
class Worker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<void()>> q;
    bool stop = false;
    std::thread thread;
public:
    Worker() : thread([this] {
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [this] {return stop || !q.empty();});
                if (q.empty()) return;
                task = std::move(q.front()); q.pop_front();
            }
            task();
        }
    }) {}
    std::future<void> submit(std::function<void()> fn) {
        std::packaged_task<void()> task(std::move(fn));
        auto f = task.get_future();
        { std::unique_lock<std::mutex> lock(mu); q.push_back(std::move(task)); }
        cv.notify_one();
        return f;
    }
    ~Worker() {
        { std::unique_lock<std::mutex> lock(mu); stop = true; }
        cv.notify_one(); thread.join();
    }
};

static void run(bool serial) {
    Worker workers[3];
    ncx::Pp4Queue queue;
    int x[4][4]{};
    int pos[4]{};
    std::atomic<int> active{0}, peak{0};
    std::vector<int> seen[4];
    for (int c = 0; c < 101; ++c) {
        int n = (c % 6) + 1;
        int offset = pos[0];
        int slot = queue.enqueue([&](int s) {
            x[1][s] = offset + n;
            pos[0] += n;
        }, [&](int i, int s, std::shared_future<void> dep) {
            return workers[i-1].submit([&, i, s, dep, offset, n]{
                if (dep.valid()) dep.get();
                assert(pos[i] == offset);
                assert(x[i][s] == offset + n + i - 1);
                int a = active.fetch_add(1)+1, p = peak.load();
                while (a > p && !peak.compare_exchange_weak(p, a)) {}
                std::this_thread::sleep_for(std::chrono::microseconds(400));
                x[(i+1)%4][s] = x[i][s] + 1;
                pos[i] += n;
                seen[i].push_back(pos[i]);
                active.fetch_sub(1);
            });
        }, serial || c == 100);
        if (serial || c == 100) assert(x[0][slot] == pos[0] + 3);
    }
    queue.drain();
    for (int i = 1; i < 4; ++i) {
        assert(pos[i] == pos[0]);
        assert(seen[i].size() == 101);
        assert(seen[i] == seen[1]);
    }
    if (serial) assert(peak == 1);
    else assert(peak > 1);
    std::cout << (serial ? "serial" : "pipeline") << " OK; 101 ordered chunks, peak worker overlap = " << peak << "\n";
}
int main() { run(true); run(false); }
