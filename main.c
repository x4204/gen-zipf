#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// NOTE: don't use random() from libc, it doesn't produce good random numbers
static uint64_t
xorshift64(void)
{
  static uint64_t x = 0x1da114c966fd16f7;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return x;
}

static double
next_double(void)
{
  int32_t a = xorshift64() >> 37;
  int32_t b = xorshift64() >> 38;
  return (a * 67108864.0 + b) / 9007199254740992.0;
}

// -----------------------------------------------------------------------------
/*
 * Computing zipfian using rejection method, based on
 * "Non-Uniform Random Variate Generation",
 * Luc Devroye, p. 550-551, Springer 1986.
 *
 * This works for s > 1.0, but may perform badly for s very close to 1.0.
 */
// https://github.com/postgres/postgres/blob/ab61f00874e5e27ec04a787505f45d797421b475/src/bin/pgbench/pgbench.c#L1227
// https://www.eirene.de/old_eirene/Devroye.pdf
static int64_t
strategy_postgres_impl(int64_t n, double s)
{
    double      b = pow(2.0, s - 1.0);
    double      x,
                t,
                u,
                v;

    /* Ensure n is sane */
    if (n <= 1)
        return 1;

    while (true)
    {
        /* random variates */
        u = next_double();
        v = next_double();

        x = floor(pow(u, -1.0 / (s - 1.0)));

        t = pow(1.0 + 1.0 / x, s - 1.0);
        /* reject if too large or out of bound */
        if (v * x * (t - 1.0) / (b - 1.0) <= t / b && x <= n)
            break;
    }
    return (int64_t) x;
}

/* random number generator: zipfian distribution from min to max inclusive */
static int64_t
strategy_postgres(int64_t min, int64_t max, double s)
{
    int64_t       n = max - min + 1;

    /* abort if parameter is invalid */
    assert(1.001 <= s && s <= 1000.0);

    return min - 1 + strategy_postgres_impl(n, s);
}

// -----------------------------------------------------------------------------
// https://github.com/numpy/numpy/blob/0a576b5c93e596a10db676ddabb7069bf637b74a/numpy/random/src/legacy/legacy-distributions.c#L390
static int64_t
strategy_numpy_legacy_impl(int64_t n, double a)
{
  double am1, b;

  am1 = a - 1.0;
  b = pow(2.0, am1);
  while (1) {
    double T, U, V, X;

    U = next_double();
    V = next_double();
    X = floor(pow(U, -1.0 / am1));
    /*
     * The real result may be above what can be represented in a signed
     * long. Since this is a straightforward rejection algorithm, we can
     * just reject this value. This function then models a Zipf
     * distribution truncated to sys.maxint.
     */
    if (X > (double)INT64_MAX || X < 1.0) {
      continue;
    }

    if ((int64_t)X > n) {
      continue;
    }

    T = pow(1.0 + 1.0 / X, am1);
    if (V * X * (T - 1.0) / (b - 1.0) <= T / b) {
      return (int64_t)X;
    }
  }
}

static int64_t
strategy_numpy_legacy(int64_t min, int64_t max, double s)
{
    int64_t       n = max - min + 1;

    /* abort if parameter is invalid */
    assert(1.001 <= s && s <= 1000.0);

    return min - 1 + strategy_numpy_legacy_impl(n, s);
}

// -----------------------------------------------------------------------------
// https://github.com/numpy/numpy/pull/27048
// https://github.com/numpy/numpy/blob/26224e9e5ad5314501df01ded6df09c4d7cfb19b/numpy/random/src/distributions/distributions.c#L1010
static int64_t
strategy_numpy_impl(int64_t n, double a) {
  double am1, b, Umin;

  if (a >= 1025) {
    return (int64_t) 1;
  }
  am1 = a - 1.0;
  b = pow(2.0, am1);
  Umin = pow(INT64_MAX, -am1);
  while (1) {
    double U01, T, U, V, X;

    U01 = next_double();
    U = U01*Umin + (1 - U01);
    V = next_double();
    X = floor(pow(U, -1.0 / am1));
    if (X > (double)INT64_MAX || X < 1.0) {
      continue;
    }
    if ((int64_t)X > n) {
      continue;
    }

    T = pow(1.0 + 1.0 / X, am1);
    if (V * X * (T - 1.0) / (b - 1.0) <= T / b) {
      return (int64_t)X;
    }
  }
}

static int64_t
strategy_numpy(int64_t min, int64_t max, double s)
{
    int64_t       n = max - min + 1;

    /* abort if parameter is invalid */
    assert(1.001 <= s && s <= 1000.0);

    return min - 1 + strategy_numpy_impl(n, s);
}

// -----------------------------------------------------------------------------
static int64_t
strategy_llm(int64_t min, int64_t max, double s)
{
  int64_t n = max - min + 1;
  double u = next_double();
  double xp = pow(n, 1.0 - s) - 1.0;
  double x = floor(pow((u * xp + 1.0), 1.0/(1.0-s)));

  int64_t r = min - 1 + x;
  if (r > max) return max;
  if (r < min) return min;
  return r;
}

// -----------------------------------------------------------------------------
int main(int argc, char** argv)
{
  if (argc != 2) {
    printf("ERROR: <strategy> not provided\n");
    printf("USAGE: ./main <strategy>\n");
    return 1;
  }
  char* strategy = argv[1];
  int64_t MN = 1;
  int64_t MX = 100;
  int64_t N = 100000;
  double S = 1.5;

  if (strcmp(strategy, "postgres") == 0) {
    for (int64_t i = 0; i < N; i += 1) {
      printf("%ld\n", strategy_postgres(MN, MX, S));
    }
  } else if (strcmp(strategy, "numpy-legacy") == 0) {
    for (int64_t i = 0; i < N; i += 1) {
      printf("%ld\n", strategy_numpy_legacy(MN, MX, S));
    }
  } else if (strcmp(strategy, "numpy") == 0) {
    for (int64_t i = 0; i < N; i += 1) {
      printf("%ld\n", strategy_numpy(MN, MX, S));
    }
  } else if (strcmp(strategy, "llm") == 0) {
    for (int64_t i = 0; i < N; i += 1) {
      printf("%ld\n", strategy_llm(MN, MX, S));
    }
  } else {
    printf("ERROR: <strategy> not supported\n");
    printf("USAGE: ./main <strategy>\n");
    return 1;
  }

  return 0;
}
