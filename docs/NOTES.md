# Design notes

The project was built in six parts. For each part: what it adds, the concepts it rests on, and
the design decisions that were made.

## Part 1: Power sampler

Reads GPU power and turns it into energy. `wattlab sample`, `wattlab probe`.

**Concepts**

- **Power and energy.** Watts are how fast energy is being used right now. Joules are the total
  used. Energy = power × time.
- **Sampling.** The sensor only gives the present reading, so it is read many times a second
  and each reading is kept with its time.
- **Trapezoid rule.** Between two readings the power is assumed to move in a straight line, so
  each slice of energy is the average of the two readings times the gap.
- **Time-weighted mean.** Average power is total energy divided by total time, not a plain
  average of the readings.
- **Background thread.** The sampler runs alongside the workload, so measuring does not pause
  the benchmark.
- **Monotonic clock.** Timestamps come from a clock that never jumps backwards.
- **Sensor refresh rate.** The sensor updates on its own schedule; sampling faster than that
  only repeats the same number.

**Decisions**

- One sensor interface with a real (NVML) and a simulated implementation, so the maths is
  tested against known answers before it is trusted on hardware.
- Fail at start-up with a plain message if the GPU cannot report power, rather than partway
  through a benchmark.
- Schedule samples at fixed points in time, so a slow read does not stretch the schedule.
- Take one extra reading at the moment of stopping, so the last slice of energy is not lost.
- Store each trace's wall-clock start time; the wall-meter comparison needs it.
- Save traces as plain CSV, so every reported number can be traced back to raw readings.

## Part 2: Benchmark runner

Wraps any workload in a measurement. `wattlab run`.

**Concepts**

- **Performance per watt.** Speed ÷ power is the same as work ÷ energy; both are units per joule.
- **Idle baseline.** The GPU draws power even when doing nothing, so that is measured first.
- **Gross and net.** Gross efficiency counts all power drawn; net counts only power above idle.
- **Warm-up.** The first run is often slower, so it is not counted.
- **Repeats and spread.** One run proves little. The mean and the CV (run-to-run wobble as a
  percentage) are reported.
- **Measured window.** Only the part between the workload's two marker lines counts.
- **Edge error.** A window rarely starts exactly on a sample, so its edges are estimated from
  neighbouring samples. Short runs are dominated by this; long runs are not.
- **Cooldown.** A pause between runs lets temperature settle.

**Decisions**

- A workload is any program that prints a number, so a C++ kernel, a Python script and Blender
  all fit without the tool knowing anything about them.
- The workload marks its own measured section; the runner timestamps each marker as it arrives.
- Save both gross and net efficiency, because they answer different questions.
- State doubts as warnings: too few samples, no markers, CV above 5%, fewer than three runs.
- Save raw traces next to the summary.
- A crashed, hung or silent workload stops the benchmark with its last output shown.
- Record GPU temperature at the start and end of each run when available.

## Part 3: Workloads

Real workloads, config files and suites. `wattlab suite`.

**Concepts**

- **GFLOPS.** One N×N matrix multiply costs 2×N³ operations; speed is operations per second in billions.
- **GPU calls return early.** The GPU works in the background, so a script must wait for it
  before stopping its timer.
- **KV cache.** The model keeps earlier tokens' work so each new token does not redo the whole context.
- **Fixed work per run.** Generation never stops early and adaptive sampling is off, so every
  run does the same work.
- **Rate and count metrics.** GFLOPS and tokens/s are speeds; megasamples is a total, so its
  efficiency is megasamples per joule.
- **Config file.** A small text file describing one benchmark, so it runs the same way every time.

**Decisions**

- Workloads are separate programs. The tool never imports PyTorch, so a heavy library cannot
  disturb the measurement.
- `{python}` in a config means "the Python running wattlab", so the workload uses the same environment.
- Commands run from the config's own folder, so a suite works from any directory.
- The cuBLAS workload and the custom-kernel template use the same matrix size.
- The KV cache on/off pair is built in as an experiment.
- A failing workload does not stop the suite; the reason goes into `suite.json`.
- Every result records GPU, driver and power source. Simulated results are labelled.
- Command-line settings override a config only when they are given.

## Part 4: Wall-meter ground truth

Checks the GPU sensor against a physical meter. `wattlab compare`, `--no-sensor`.

**Concepts**

- **Two different measurements.** The sensor sees the graphics card; the wall meter sees the
  whole machine plus adapter loss.
- **Compare the rise, not the level.** Busy minus idle cancels whatever was already running.
- **Clock offset.** The meter and the PC disagree on the time, so one log is slid against the
  other until the shapes match.
- **Correlation.** A score for how well two series rise and fall together; the best-scoring shift wins.
- **Guard band.** The first and last moments of each section are left out, because power is
  still stepping and a slow meter lags.
- **Adapter efficiency.** An adapter delivers less than it draws, so 1 W more at the GPU shows
  up as more than 1 W at the wall.
- **Line fit.** Across runs at different power levels, the slope says how many wall watts
  appear per sensor watt.

**Decisions**

- Say in the output that a wall meter bounds the sensor and does not prove it exact.
- Re-average the sensor over the same trimmed stretch as the meter.
- Warn about results that cannot be physically right (the sensor rising more than the wall).
- Guess columns and time formats from the log's header, with flags to override.
- Reject a log that does not cover the whole benchmark, showing both time ranges.
- Never choose a clock shift that would slide the benchmark off the end of the meter log, and
  flag the alignment as ambiguous when a different shift matches almost as well. (Found by
  running the README's own quick start on a clean copy: a regular cycle of short runs matched
  itself one cycle late.)
- Support a GPU with no power sensor: record timing only, then take all power from the meter.
- Save the clock time of every measured section and the idle trace.

## Part 5: Report

Turns a results folder into a readable page. `wattlab report`.

**Concepts**

- **Reproducible report.** The report measures nothing; it recomputes everything from saved files.
- **Median run.** The trace chart shows the typical run, not the best or worst.
- **Normalised spread.** Each run is plotted as a percentage away from its workload's mean, so
  workloads with different units share one axis.
- **Like-for-like comparison.** Only workloads with the same metric are ranked against each other.

**Decisions**

- Findings are generated from the data, never typed by hand.
- Simulated sensors and meters put a banner at the top of the report; a fake meter log carries
  a marker line so the label survives saving and reloading.
- Workloads with different units never share a chart axis.
- Chart colours were checked for colour-blind safety, and every charted value also appears in a table.
- Charts need matplotlib; tables and findings are written without it.
- With no GPU sensor, the report switches to wall-meter power and says so.

## Part 6: The finished project

Machine check, documentation, continuous testing. `wattlab doctor`.

**Concepts**

- **Preflight check.** Find out what a machine can do before spending an hour measuring on it.
- **Runbook.** A written procedure, so a measurement can be repeated by someone else and give
  the same answer.
- **Continuous integration.** The test suite runs automatically on every change.
- **Portable tests.** Timers and process start-up differ between operating systems, so timing
  checks need tolerances that hold on all of them.

**Decisions**

- `doctor` changes nothing on the machine and always finishes, even with no GPU.
- Only `results/published/` is tracked by git, so trial runs and simulated data stay out of the repository.
- The example report in `docs/` is labelled as simulated in its title, banner and folder name.
- The README states the method's limits next to its claims.
- The finished folder was unpacked somewhere clean, installed into a fresh environment, and the
  README's commands were run exactly as written. That run found a bug the tests had missed.
- Python 3.11 or newer is required, which removes one dependency (the TOML reader is built in).
