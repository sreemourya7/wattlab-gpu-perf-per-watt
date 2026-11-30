# Method

How wattlab produces each number, and why it is done that way.

## 1. From power readings to energy

A power sensor reports one thing: watts, right now. A benchmark needs the total energy over
a stretch of time, in joules (1 joule = 1 watt for 1 second).

- **Sampling.** A background thread reads the sensor at a fixed rate (10 times a second by
  default) and stores each reading with its time. The readings together are a *trace*.
- **Integration.** Energy is the area under the trace. Between two neighbouring readings the
  power is assumed to move in a straight line, so each slice is
  `average of the two readings × time between them` (the trapezoid rule).
- **Average power** is `energy ÷ time`, not a plain average of the readings. The two differ
  whenever readings are unevenly spaced.
- **Timing.** Readings are scheduled at fixed points in time (start + 1 period, start + 2
  periods, ...) so that a slow read does not push every later reading back. Times come from a
  clock that never jumps backwards. One extra reading is taken at the moment sampling stops.

The sensor updates its value on its own schedule. `wattlab probe` reads it as fast as possible
and reports the typical gap between changes; sampling faster than that returns repeats.

## 2. One benchmark

```
idle baseline → warm-up run (discarded) → measured run × N, with a cooldown between runs
```

- **Idle baseline.** Power with nothing running. It is subtracted to get the power the
  workload *added*.
- **Warm-up.** The first run is often different: libraries initialise, clocks ramp, caches
  fill. It is run and thrown away.
- **Measured section.** The workload prints `WATTLAB_BEGIN` and `WATTLAB_END` around its timed
  work. Only that section counts, so loading a model or building a scene is excluded. The
  section's edges rarely fall exactly on a reading, so one estimated point is added at each
  edge from the neighbouring readings.
- **Fixed work.** Each bundled workload does the same work every run: text generation never
  stops early, and Blender's adaptive sampling and denoising are off.
- **Cooldown.** A pause between runs lets temperature settle. GPU temperature is recorded at
  the start and end of every run when the card reports it.

## 3. Efficiency

```
efficiency = work done ÷ energy used          (units per joule)
```

For a speed metric (GFLOPS, tokens per second) this is the same as `speed ÷ average power`,
because (units/second) ÷ (joules/second) = units/joule. For a total-work metric (megasamples
rendered) it is `work ÷ energy` directly.

Two figures are reported for every workload:

| Figure | Power counted | Answers |
|---|---|---|
| Overall | Everything the GPU drew | "What does running this cost?" |
| Above idle | Only the power above the idle baseline | "What did the workload itself add?" |

## 4. Repeats and spread

Each workload is measured several times (5 by default). The report gives the mean and the
**coefficient of variation** (CV): the standard deviation as a percentage of the mean. A CV
above 5% is flagged.

## 5. Checking against a wall meter

The GPU sensor and a wall meter do not measure the same thing.

| | Sees |
|---|---|
| GPU sensor | The graphics card |
| Wall meter | The whole machine, plus what the power adapter loses as heat |

So the raw numbers are never compared. The comparison is between how much each one **rises**
when the workload starts (busy − idle). Whatever was already running at idle cancels out.

1. **Read the meter log.** A CSV with a time column and a watts column. Column names, the
   delimiter and the time format are detected, and can be set by hand.
2. **Align the clocks.** The meter's clock and the PC's differ by some seconds. Every shift in
   a range (±30 s by default) is tried; for each, the meter is read at the times of the GPU
   trace and the two series are scored by correlation. The best-scoring shift wins. Without a
   GPU sensor, a 0/1 "inside a measured section" signal is used as the reference instead.
   A shift is only allowed if the meter log still covers the whole benchmark after it, and if
   a clearly different shift scores almost as well (a benchmark that is a regular cycle of
   short runs looks the same one cycle later) the result is flagged as ambiguous.
3. **Guard bands.** A short stretch at each end of every section is left out (two meter
   intervals, at least 1 second), because power is still stepping there and a slow meter lags.
   The GPU sensor is re-averaged over exactly the same trimmed stretch.
4. **Report.** The rise at the wall, the rise at the sensor, and the sensor's share of the
   wall rise. With an adapter efficiency supplied, the remainder is split into adapter loss and
   other parts of the machine.
5. **Line fit.** Across runs at different power levels, a straight line is fitted to wall rise
   against sensor rise. Its slope is "watts at the wall per extra watt the sensor reports".
   With an accurate sensor and an adapter of efficiency η the slope should be near 1/η.

### What this can and cannot show

It can show that the sensor's rise is consistent with the wall (a share below 100%, a slope
near 1/η, a tight fit), and it flags results that cannot be physically right (the sensor rising
more than the wall). It cannot prove the sensor exact, because the wall also sees extra CPU,
fan and memory power. Isolating the card needs measurement on the card's own supply rails.

## 6. Sources of error, and what the tool does about each

| Source | Effect | Handling |
|---|---|---|
| Few readings in a section | Edges dominate; result biased low | Warning below 10 readings; bundled workloads run 30 s |
| No begin/end markers | Start-up and shutdown are measured | Warning |
| Run-to-run variation | A single run misleads | Repeats; CV reported; warning above 5% |
| Thermal drift | Later runs slower or hungrier | Cooldown; temperature recorded per run |
| Slow meter | Too few meter readings per section | Warning below 5 readings |
| Clock misalignment | Busy sections compared with idle time | Automatic alignment; match score reported; warning below 0.5 or when ambiguous |
| Laptop battery charging | Wall power not from the workload | Runbook: charge to full first |

## 7. Simulated data

`--sim` replaces the GPU sensor with a simulated one, and `fake-meter` invents a wall-meter
log from a known model (`wall = base + (GPU + extra CPU) ÷ adapter efficiency`). They exist to
test the pipeline against known answers. Results made with either are marked in the saved
files and carry a banner in the report.
