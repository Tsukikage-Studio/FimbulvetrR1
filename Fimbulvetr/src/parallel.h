#pragma once
// Spin-first persistent thread pool: the main thread and worker threads pull
// small task chunks from an atomic queue together (dynamic load balancing,
// suits hybrid big.LITTLE cores)
// Task publishing goes through the gen_ atomic counter; workers spin for a
// short while before blocking on the condition variable, so a single matvec
// does not wake all 16 threads

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define FROST_PAUSE() _mm_pause()
#else
#define FROST_PAUSE() ((void)0)
#endif

class ThreadPool {
public:
    explicit ThreadPool(int nThreads) : nThreads_(nThreads < 1 ? 1 : nThreads) {
        for (int i = 1; i < nThreads_; i++) {
            workers_.emplace_back([this, i] { workerLoop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cvWork_.notify_all();
        for (auto& t : workers_) t.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Splits [0, n) into small chunks and dispatches them dynamically to all threads (main thread included)
    void parallelFor(int n, const std::function<void(int, int)>& fn) {
        if (n <= 0) return;
        if (nThreads_ <= 1 || n < 2) {
            fn(0, n);
            return;
        }
        job_ = &fn;
        taskN_ = n;
        chunk_ = (n + nThreads_ * 4 - 1) / (nThreads_ * 4);
        if (chunk_ < 1) chunk_ = 1;
        next_.store(0, std::memory_order_relaxed);
        active_.store(nThreads_, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(m_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cvWork_.notify_all();

        runTask(); // the main thread works too
        active_.fetch_sub(1, std::memory_order_acq_rel);
        while (active_.load(std::memory_order_acquire) != 0) FROST_PAUSE();
        job_ = nullptr;
    }

    int threadCount() const { return nThreads_; }

private:
    void runTask() {
        for (;;) {
            int b = next_.fetch_add(chunk_, std::memory_order_relaxed);
            if (b >= taskN_) break;
            int e = b + chunk_;
            if (e > taskN_) e = taskN_;
            (*job_)(b, e);
        }
    }

    void workerLoop(int) {
        uint64_t seen = 0;
        for (;;) {
            if (stop_.load(std::memory_order_acquire)) return;
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                bool noticed = false;
                for (int it = 0; it < 20000; ++it) {
                    FROST_PAUSE();
                    if (gen_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire)) {
                        noticed = true;
                        break;
                    }
                }
                if (!noticed) {
                    std::unique_lock<std::mutex> lk(m_);
                    cvWork_.wait(lk, [this, seen] {
                        return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_acquire) != seen;
                    });
                }
                if (stop_.load(std::memory_order_acquire)) return;
                g = gen_.load(std::memory_order_acquire);
            }
            seen = g;
            runTask();
            active_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    int nThreads_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cvWork_;
    const std::function<void(int, int)>* job_ = nullptr;
    int taskN_ = 0;
    int chunk_ = 1;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> active_{0};
    std::atomic<int> next_{0};
    std::atomic<bool> stop_{false};
};
