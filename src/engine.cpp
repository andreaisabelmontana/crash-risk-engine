// Estimates P(at least k of N assets fall below -x on one day) when returns
// follow a multivariate normal or Student-t distribution.
//
// Usage: engine MODEL_FILE K X TRIALS THREADS SEED METHOD
//   METHOD is "plain" or "importance".
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t kBlock = 8192;
constexpr double kTwoPi = 6.283185307179586;

// xoshiro256++ seeded through splitmix64. Each block of trials owns a stream,
// so threads share nothing and the answer does not depend on their number.
class Random {
 public:
  Random(uint64_t seed, uint64_t stream) {
    uint64_t x = mix(seed) ^ mix(stream + 0x9E3779B97F4A7C15ULL);
    for (auto& word : s_) word = mix(x += 0x9E3779B97F4A7C15ULL);
  }
  double uniform() { return ((next() >> 11) + 0.5) * 0x1.0p-53; }
  double normal() {
    if (has_spare_) { has_spare_ = false; return spare_; }
    const double r = std::sqrt(-2.0 * std::log(uniform())), a = kTwoPi * uniform();
    spare_ = r * std::sin(a);
    has_spare_ = true;
    return r * std::cos(a);
  }
  // Marsaglia-Tsang, for shape >= 1 and unit scale.
  double gamma(double shape) {
    const double d = shape - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
      const double z = normal(), t = 1.0 + c * z;
      if (t <= 0) continue;
      const double v = t * t * t;
      if (std::log(uniform()) < 0.5 * z * z + d - d * v + d * std::log(v)) return d * v;
    }
  }

 private:
  static uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    const uint64_t out = rotl(s_[0] + s_[3], 23) + s_[0], t = s_[1] << 17;
    s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
    s_[2] ^= t; s_[3] = rotl(s_[3], 45);
    return out;
  }
  uint64_t s_[4];
  double spare_ = 0;
  bool has_spare_ = false;
};

struct Model {
  int n = 0;
  double dof = 0;               // 0 means normal
  std::vector<double> mean, l;  // l is the row-major Cholesky factor of the scale matrix
};

Model read(const std::string& path) {
  std::ifstream in(path);
  Model m;
  if (!(in >> m.n >> m.dof) || m.n < 1) throw std::runtime_error("cannot read model file");
  if (m.dof != 0 && m.dof <= 2) throw std::runtime_error("degrees of freedom must exceed 2");
  m.mean.resize(m.n);
  std::vector<double> a(m.n * m.n);
  for (auto& v : m.mean) in >> v;
  for (auto& v : a) in >> v;
  if (!in) throw std::runtime_error("model file is incomplete");
  m.l.assign(m.n * m.n, 0);
  for (int i = 0; i < m.n; ++i)
    for (int j = 0; j <= i; ++j) {
      double sum = a[i * m.n + j];
      for (int k = 0; k < j; ++k) sum -= m.l[i * m.n + k] * m.l[j * m.n + k];
      if (i == j && sum <= 0) throw std::runtime_error("scale matrix is not positive definite");
      m.l[i * m.n + j] = i == j ? std::sqrt(sum) : sum / m.l[j * m.n + j];
    }
  return m;
}

// Where to sample from. Shift moves the normals and stretch scales the
// chi-square draw; likelihood weights undo both, so the estimate stays unbiased.
struct Tilt {
  std::vector<double> shift;
  double stretch = 1;
};

struct Sums {
  double w = 0, w2 = 0, chi = 0;
  int64_t hits = 0;
  std::vector<double> z;
};

Sums simulate(const Model& m, const Tilt& tilt, int hits_needed, double x, int64_t trials,
              uint64_t seed, uint64_t first_stream, bool learn) {
  const int n = m.n;
  const int64_t blocks = (trials + kBlock - 1) / kBlock;
  std::vector<Sums> per_block(blocks);
  double shift2 = 0;
  for (double s : tilt.shift) shift2 += s * s;
#pragma omp parallel
  {
    std::vector<double> z(n);
#pragma omp for schedule(static)
    for (int64_t b = 0; b < blocks; ++b) {
      Random rng(seed, first_stream + b);
      Sums s;
      if (learn) s.z.assign(n, 0);
      const int64_t count = std::min(kBlock, trials - b * kBlock);
      for (int64_t t = 0; t < count; ++t) {
        double dot = 0;
        for (int i = 0; i < n; ++i) {
          z[i] = rng.normal() + tilt.shift[i];
          dot += z[i] * tilt.shift[i];
        }
        double chi = 1, scale = 1;
        if (m.dof > 0) {
          chi = 2 * tilt.stretch * rng.gamma(m.dof / 2);
          scale = std::sqrt(m.dof / chi);
        }
        int crashed = 0;
        for (int i = 0; i < n && crashed < hits_needed && crashed + n - i >= hits_needed; ++i) {
          double r = 0;
          const double* row = &m.l[i * n];
          for (int j = 0; j <= i; ++j) r += row[j] * z[j];
          crashed += m.mean[i] + scale * r < -x;
        }
        if (crashed < hits_needed) continue;
        double log_w = 0.5 * shift2 - dot;
        if (m.dof > 0)
          log_w += m.dof / 2 * std::log(tilt.stretch) - chi / 2 * (1 - 1 / tilt.stretch);
        const double w = std::exp(log_w);
        s.w += w; s.w2 += w * w; ++s.hits;
        if (learn) {
          s.chi += w * chi;
          for (int i = 0; i < n; ++i) s.z[i] += w * z[i];
        }
      }
      per_block[b] = std::move(s);
    }
  }
  // Adding blocks in order keeps the result bit-for-bit identical across thread counts.
  Sums total;
  total.z.assign(n, 0);
  for (const auto& s : per_block) {
    total.w += s.w; total.w2 += s.w2; total.chi += s.chi; total.hits += s.hits;
    if (learn) for (int i = 0; i < n; ++i) total.z[i] += s.z[i];
  }
  return total;
}

// Cross-entropy search: start from an easier threshold where crashes are common,
// learn where they happen, and raise the threshold until it reaches the target.
Tilt find_tilt(const Model& m, int k, double x, uint64_t seed) {
  constexpr int64_t kPilot = 4 * kBlock;
  Tilt tilt{std::vector<double>(m.n, 0.0), 1};
  uint64_t stream = uint64_t{1} << 62;
  double reached = 0;
  for (int round = 0; round < 40; ++round, stream += kPilot) {
    double level = x;
    Sums s = simulate(m, tilt, k, level, kPilot, seed, stream, true);
    for (int step = 0; s.hits < kPilot / 50 && step < 30; ++step) {
      level = reached + (level - reached) * 0.7;
      s = simulate(m, tilt, k, level, kPilot, seed, stream, true);
    }
    if (s.hits == 0) break;
    for (int i = 0; i < m.n; ++i) tilt.shift[i] = s.z[i] / s.w;
    if (m.dof > 0) tilt.stretch = s.chi / s.w / m.dof;
    if (level == x && reached == x) break;
    reached = level;
  }
  return tilt;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 8) throw std::runtime_error("expected MODEL K X TRIALS THREADS SEED METHOD");
    const Model m = read(argv[1]);
    const int k = std::atoi(argv[2]), threads = std::atoi(argv[5]);
    const double x = std::atof(argv[3]);
    const int64_t trials = std::atoll(argv[4]);
    const uint64_t seed = std::strtoull(argv[6], nullptr, 10);
    const std::string method = argv[7];
    if (k < 1 || k > m.n || trials < 2 || threads < 1 || (method != "plain" && method != "importance"))
      throw std::runtime_error("invalid argument");
    omp_set_num_threads(threads);
    const double start = omp_get_wtime();
    const Tilt tilt = method == "importance" ? find_tilt(m, k, x, seed)
                                             : Tilt{std::vector<double>(m.n, 0.0), 1};
    const Sums s = simulate(m, tilt, k, x, trials, seed, 0, false);
    const double seconds = omp_get_wtime() - start, p = s.w / trials;
    const double error = std::sqrt(std::max(0.0, s.w2 / trials - p * p) / (trials - 1));
    std::printf("{\"probability\": %.17g, \"std_error\": %.17g, \"hits\": %lld, \"seconds\": %.6f}\n",
                p, error, static_cast<long long>(s.hits), seconds);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine: %s\n", e.what());
    return 1;
  }
}
