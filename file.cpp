#include <iostream>
#include <unordered_map>
#include <list>
#include <mutex>
#include <thread>
#include <vector>
#include <random>
#include <chrono>
#include <atomic>

// Simple fake mutex used for the single-threaded baseline implementation.
struct FakeMutex {
    void lock() {}
    void unlock() {}
};

// Generic LRU cache with pluggable mutex type.
// When Mutex = FakeMutex the cache is NOT thread-safe and intended only
// for single-threaded use. When Mutex = std::mutex the cache is safe
// for concurrent use from multiple threads.

template <typename Key, typename Value, typename Mutex = std::mutex>
class LRUCache {
public:
    explicit LRUCache(std::size_t capacity) : capacity_(capacity) {}

    // Disable copying to avoid accidental sharing without synchronization
    LRUCache(const LRUCache&) = delete;
    LRUCache& operator=(const LRUCache&) = delete;

    // Insert or update a key/value pair.
    void put(const Key& key, const Value& value) {
        std::lock_guard<Mutex> lock(mutex_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            // Update existing value and move node to front (most recent).
            it->second->second = value;
            list_.splice(list_.begin(), list_, it->second);
        } else {
            // Insert new node at front.
            list_.emplace_front(key, value);
            map_[key] = list_.begin();
            // Evict least recently used if capacity exceeded.
            if (map_.size() > capacity_) {
                auto last = list_.end();
                --last;
                map_.erase(last->first);
                list_.pop_back();
            }
        }
    }

    // Retrieve a value by key. Returns true on hit, false on miss.
    bool get(const Key& key, Value& out) {
        std::lock_guard<Mutex> lock(mutex_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        // Move accessed node to front to mark it as most recently used.
        list_.splice(list_.begin(), list_, it->second);
        out = it->second->second;
        return true;
    }

    // Optional: erase a key. Returns true if removed.
    bool erase(const Key& key) {
        std::lock_guard<Mutex> lock(mutex_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        list_.erase(it->second);
        map_.erase(it);
        return true;
    }

    std::size_t size() const {
        std::lock_guard<Mutex> lock(mutex_);
        return map_.size();
    }

private:
    using ListIt = typename std::list<std::pair<Key, Value>>::iterator;

    std::size_t capacity_;
    std::list<std::pair<Key, Value>> list_; // front = most recent, back = least
    std::unordered_map<Key, ListIt> map_;
    mutable Mutex mutex_;
};

// --------------------------- Benchmark helpers ---------------------------

using Clock = std::chrono::steady_clock;

// Simple workload: random get/put mix.

template <typename Cache>
std::uint64_t run_workload(Cache& cache,
                           int thread_id,
                           std::uint64_t operations,
                           int key_space,
                           std::atomic<bool>& start_flag) {
    // Thread-local RNG
    std::mt19937 rng(static_cast<unsigned>(Clock::now().time_since_epoch().count()) + thread_id);
    std::uniform_int_distribution<int> key_dist(0, key_space - 1);
    std::uniform_int_distribution<int> op_dist(0, 99); // for read/write ratio

    // Busy-wait until all threads are ready to start together.
    while (!start_flag.load(std::memory_order_acquire)) {
        // spin
    }

    std::uint64_t executed = 0;
    for (std::uint64_t i = 0; i < operations; ++i) {
        int k = key_dist(rng);
        int op = op_dist(rng);
        if (op < 70) { // ~70% gets, 30% puts
            int value;
            cache.get(k, value);
        } else {
            cache.put(k, thread_id * 1000000 + static_cast<int>(i));
        }
        ++executed;
    }
    return executed;
}

// Measure operations/second for a single-threaded workload on a non-concurrent cache.

double benchmark_single_threaded(std::size_t capacity,
                                 std::uint64_t operations,
                                 int key_space) {
    LRUCache<int, int, FakeMutex> cache(capacity);
    std::atomic<bool> start_flag(false);

    auto start = Clock::now();
    start_flag.store(true, std::memory_order_release);
    std::uint64_t executed = run_workload(cache, 0, operations, key_space, start_flag);
    auto end = Clock::now();

    std::chrono::duration<double> elapsed = end - start;
    return executed / elapsed.count();
}

// Measure operations/second for concurrent workload on a thread-safe cache.

double benchmark_concurrent(std::size_t capacity,
                            int num_threads,
                            std::uint64_t operations_per_thread,
                            int key_space) {
    LRUCache<int, int, std::mutex> cache(capacity);
    std::atomic<bool> start_flag(false);

    std::vector<std::thread> threads;
    std::vector<std::uint64_t> executed(num_threads, 0);

    auto worker = [&](int id, std::uint64_t ops) {
        executed[id] = run_workload(cache, id, ops, key_space, start_flag);
    };

    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back(worker, i, operations_per_thread);
    }

    auto start = Clock::now();
    start_flag.store(true, std::memory_order_release);

    for (auto& t : threads) t.join();

    auto end = Clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::uint64_t total_ops = 0;
    for (int i = 0; i < num_threads; ++i) total_ops += executed[i];

    return total_ops / elapsed.count();
}

int main() {
    const std::size_t capacity = 1000;              // cache holds up to 1000 keys
    const int key_space = 5000;                     // keys range from 0..4999
    const std::uint64_t ops_single = 2000000;       // 2M operations baseline

    std::cout << "Advanced Concurrent LRU Cache Benchmark\n";
    std::cout << "Capacity: " << capacity << ", key space: " << key_space << "\n";

    // ---------- Single-threaded baseline (no real locking) ----------
    double single_throughput = benchmark_single_threaded(capacity, ops_single, key_space);
    std::cout << "Single-threaded baseline throughput: "
              << single_throughput << " ops/sec" << std::endl;

    // ---------- Concurrent benchmark ----------
    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (hw_threads <= 0) hw_threads = 10; // fallback when hardware_concurrency is unknown
    int num_threads = std::max(10, hw_threads); // ensure at least 10 threads as required

    const std::uint64_t ops_per_thread = 100000; // per assignment suggestion

    std::cout << "Running concurrent benchmark with " << num_threads
              << " threads, " << ops_per_thread << " ops/thread..." << std::endl;

    double concurrent_throughput = benchmark_concurrent(capacity, num_threads,
                                                        ops_per_thread, key_space);
    std::cout << "Concurrent throughput: " << concurrent_throughput
              << " ops/sec (" << num_threads << " threads)" << std::endl;

    std::cout << "Throughput scaling (concurrent / single-threaded): "
              << (concurrent_throughput / single_throughput) << "x" << std::endl;

    return 0;
}
