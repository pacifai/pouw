// Exact pair counts for dense BF16 normal magnitudes, in native byte order.
// The Python wrapper validates the input and decodes the triangular result.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

using Word = std::uint16_t;
using Record = std::array<Word, 8>;

int main() {
    Word dims[2];
    if (std::fread(dims, sizeof(Word), 2, stdin) != 2) return 1;
    const int n = dims[0], k = dims[1];
    if (n < 2 || n > 8192 || k < 16 || k > 16384 || k % 16 != 0) return 1;
    std::vector<Word> shift(n), a(n * k);
    if (std::fread(shift.data(), sizeof(Word), n, stdin) != shift.size() ||
        std::fread(a.data(), sizeof(Word), a.size(), stdin) != a.size()) return 1;

    std::vector<Record> out(n * (n - 1) / 2);
    std::atomic<int> next{1};
    auto run = [&]() {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n) return;
            for (int j = 0; j < i; ++j) {
                auto &row = out[i * (i - 1) / 2 + j];
                row.fill(k + 16);
                int left = 0, right = 0, different = 0, h = 0, d = 0;
                const int si = shift[i] * 128, sj = shift[j] * 128;
                for (int e = 16; e <= k; e += 16) {
                    for (int r = e - 16; r < e; ++r) {
                        const Word x = a[i * k + r], y = a[j * k + r];
                        // Multiplying a normal by two adds 128 to its magnitude word.
                        left += (x + si >= y + sj + 128);
                        right += (y + sj >= x + si + 128);
                        different += (x != y);
                    }
                    // The last column certifies h=1 independently of the original plan.
                    if (row[7] > k && std::min(left, right) >= 2) row[7] = e;
                    while (h < 4 && std::min(left, right) >= (16 << h)) row[h++] = e;
                    while (d < 3 && different >= (48 << d)) row[4 + d++] = e;
                    if (h == 4 && d == 3) break;
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < 4; ++i) pool.emplace_back(run);
    for (auto &worker : pool) worker.join();
    static_assert(sizeof(Record) == 8 * sizeof(Word));
    return std::fwrite(out.data(), sizeof(Record), out.size(), stdout) == out.size() ? 0 : 1;
}
