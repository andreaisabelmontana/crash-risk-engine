# Crash Risk Engine

How often will most of the market fall sharply on the same day? This C++ and Python project estimates that probability with Monte Carlo simulation, then checks it against years the model has not seen.

## Result

Both models were fitted on daily returns of 17 US industries from 2000 to 2014, then compared with 2,975 trading days from January 2015 to October 2026.

| Event on one day | Actual days | Normal model | Student-t model |
| --- | ---: | ---: | ---: |
| 9 or more industries fall over 2% | 101 | 175.3 | 142.8 |
| 9 or more fall over 3% | 36 | 31.3 | 50.0 |
| 9 or more fall over 4% | 15 | 3.6 | 20.9 |
| 9 or more fall over 5% | 8 | 0.25 | 10.1 |
| 15 or more fall over 5% | 3 | 0.0006 | 1.7 |

The normal model almost rules out the worst days. The Student-t model, fitted with 3.8 degrees of freedom, gets much closer. It is not better everywhere: both overestimate 2% days, and the normal model is closer at 3%.

## How it works

1. **Fit:** expectation-maximisation estimates the mean, scale matrix and tail weight.
2. **Simulate:** a C++ engine draws correlated returns and counts industries below the threshold.
3. **Focus on rare events:** a cross-entropy search finds where crashes happen. Importance sampling draws more trials there, and likelihood weights correct for it.
4. **Run in parallel:** every block of 8,192 trials has its own random stream, so the answer is identical for any number of threads.

## Speed

Ten million plain trials of 17 industries on an 8-core AMD Ryzen 9 270, best of three runs:

| Threads | Seconds | Speedup |
| ---: | ---: | ---: |
| 1 | 14.1 | 1.0x |
| 2 | 7.3 | 1.9x |
| 4 | 4.2 | 3.4x |
| 8 | 2.4 | 6.0x |
| 16 | 1.7 | 8.4x |

For the rarest event above, importance sampling cut the variance 388 times with the same number of trials. After counting its extra running time, the gain is about 310 times.

## Run it

Needs a C++17 compiler with OpenMP, CMake and Python 3.10 or later.

```bash
pip install -r requirements.txt
cmake -S . -B build
cmake --build build
pytest
python -m crashrisk.study
```

The study downloads its data from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The data is not stored here. Full results are in [results/study.json](results/study.json).

## Checks

The 11 tests compare the engine with exact answers: the Student-t distribution for one asset, and numerical integration for joint normal crashes. They also check that both sampling methods agree, that results match across thread counts, and that the fit recovers known tails.

## Limits

- The model treats days as independent. Real crash days cluster, so it cannot say when a crash will come.
- One tail weight is shared by all industries.
- The worst events are rare: only 8 and 3 test days for the last two rows.
- This is a study, not investment advice.

---

Inspired by [gpu-montecarlo-risk](https://github.com/javidsegura/gpu-montecarlo-risk) by javidsegura and team.
