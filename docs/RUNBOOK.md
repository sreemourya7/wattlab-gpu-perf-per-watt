# Runbook: measuring a real machine

A checklist for taking measurements that are worth publishing. Commands are for Windows
PowerShell; on Linux or macOS only the path separators and the activate line differ.

Run on Windows itself rather than inside WSL, so the GPU's power sensor is read directly.

## 0. Install (once)

Use a virtual environment where the CUDA build of PyTorch already works, or make a new one
and install PyTorch's CUDA build into it following pytorch.org.

```powershell
cd wattlab
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install transformers          # numpy and matplotlib come with the dev extra
```

## 1. Check the machine

```powershell
pytest
wattlab doctor
```

`doctor` prints one line per item. The line that decides the rest of this runbook is
**GPU power sensor**:

| It says | Meaning | Use |
|---|---|---|
| `[ ok ] ... reads 12.3 W right now` | The GPU reports its own power | The normal path below |
| `[ no ] ... does not report power` | Common on laptop GPUs | Add `--no-sensor` in step 4, and a wall meter is required |

## 2. Prepare the machine

Small things change power by several watts. Hold them still:

- Plug in the charger and wait until the **battery is at 100%**. A charging battery draws
  power that has nothing to do with the workload.
- Set the Windows power mode to **Best performance**.
- Fix the **screen brightness** and leave it. Turn off auto-brightness and the screen saver.
- Close browsers, chat apps and anything that syncs or updates.
- On a laptop with two graphics chips, make sure Python uses the NVIDIA one
  (`wattlab doctor` must show CUDA ready).
- Let the machine sit idle for two minutes before starting, and do not touch it during a run.

## 3. Quick checks on the GPU

```powershell
wattlab sample --seconds 10                      # idle power
wattlab run --config workloads\matmul-cublas.toml --repeats 1 --warmup 0     # one short benchmark
wattlab probe                                    # run this in a second window while the benchmark is busy
```

`probe` reports how often the sensor refreshes. If it refreshes slower than 10 times a second,
that is fine; it only means faster sampling would add nothing.

## 4. Run the suite

If a wall meter is being used, **start its log first** (step 5 explains the meter).

```powershell
wattlab suite workloads --out results\laptop-run1
```

- No GPU power sensor: `wattlab suite workloads --no-sensor --out results\laptop-run1`
- Blender not installed: that workload is reported as failed and the rest carry on. To include
  it, install Blender and put the full path to `blender.exe` in `workloads\blender-cycles.toml`.
- A hand-written kernel: copy `workloads\sgemm-custom.toml.example` to
  `workloads\sgemm-custom.toml`, point it at the binary, and make the binary print the two
  marker lines and its `GFLOPS:` line as described in that file.

The suite takes roughly five minutes per workload. Stop the meter's log when it finishes.

## 5. The wall meter (optional, required with `--no-sensor`)

Any plug-in power meter works. In order of usefulness:

1. **A meter that logs to a file** with a reading every second or so. Export the log as CSV.
2. **A meter with only a display.** Read it by hand while the machine is idle and again while a
   workload is busy (note a few readings and average them).

The meter's clock does not need to match the PC's. Then:

```powershell
# a logged CSV
wattlab compare results\laptop-run1 --meter-csv meter.csv --adapter-efficiency 0.88

# hand-read values, one workload at a time
wattlab compare results\laptop-run1\matmul-cublas --manual-idle 47 --manual-busy 132
```

If the columns are not found, name them: `--time-col "Timestamp" --watts-col "Power (W)"`.
If the time format is not understood, give it: `--time-format "%m/%d/%Y %H:%M:%S"`.
`--adapter-efficiency` is optional; use the figure on the charger's label if it has one.

Check two things in the output:

- **Clock offset ... match 0.9x.** A match below 0.5 means the log probably does not cover
  the run, or the wrong columns were read.
- **GPU sensor accounts for N% of the rise at the wall.** It should be below 100%.

## 6. Write the report

```powershell
wattlab report results\laptop-run1 --title "GTX 1650 laptop: performance per watt"
```

Open `results\laptop-run1\report.md`. Read the **Measurement notes** section first: it lists
everything the tool was unsure about. A second run on another day is the best check of all;
the two reports should agree within the spread they each report.

## 7. Publish

```powershell
mkdir results\published
Copy-Item results\laptop-run1 results\published\laptop-gtx1650 -Recurse
git add results\published
```

Only `results\published` is tracked by git; everything else under `results` is ignored.

## What to keep for the write-up

- The `doctor` output (GPU, driver, library versions).
- The suite's final summary table.
- `report.md` and its `charts` folder.
- The meter's make and model, and how often it logs.
