# SensorRecover

**Sensor Data Recovery System Using Numerical Interpolation Techniques** is a Numerical Analysis semester project. SensorRecover detects gaps in IIoT datasets, estimates readings from nearby observations, and compares interpolation methods with known measurements. The control room and simulator use CSV data and run locally in Streamlit without connected hardware.

## Setup

Use Python 3.11 or newer with compatible package wheels. The application was verified with Python 3.12 on Windows. Run these commands from the project folder in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address shown by Streamlit, typically `http://localhost:8501`. To run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

On macOS or Linux, use `.venv/bin/python` in the last three commands. With the virtual environment activated, the equivalent commands are `pip install -r requirements.txt`, `streamlit run app.py`, and `python -m pytest`.

## Vercel deployment

Import this repository as a Vercel project with the repository root as its root directory. `vercel.json` selects the Python preset and enables Fluid Compute. The Python runtime reads `asgi:app` from `pyproject.toml`. This entry point serves the same Streamlit dashboard as the local command.

The Streamlit and numerical dependencies require Vercel's Large Functions support. New projects are enrolled automatically. For an existing project that reports a bundle-size error, add `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` to that environment in the Vercel project's settings, then redeploy.

Vercel ends WebSocket connections at the function's configured duration. Live readings are held in memory and can be lost if the browser reconnects to a different instance. Each instance also keeps its own uploaded files, charts, and downloads. Use a persistent Streamlit host if your demo needs uninterrupted sessions or reliable cross-request access to session files.

## Dataset

The bundled `datasets/iiot_all_sensors_missing_values.csv` contains 1,000 time records and 1,147 missing readings (7.65% of 15,000 sensor cells). The missing readings were artificially introduced for the academic demonstration.

Its 15 sensor parameters are temperature, vibration, pressure, humidity, rotation speed, voltage, current, oil level, load, motor temperature, gearbox temperature, sound level, fan speed, reactive power, and active power. The file also contains the original timestamp and the machine failure classification indicator.

Upload a UTF-8 comma-separated file with a unique header, unique valid timestamps, and at least one numerical sensor column. Select its time column. ISO 8601 timestamps are recommended. The sample uses month/day/year and a 24-hour clock. Timezone offsets are respected and naive timestamps use their recorded clock as UTC. Use **Exclude IDs or other metadata** for numeric IDs and categorical codes. Blank cells and common missing markers such as `NA`, `NaN`, and `null` are treated as gaps. Non-numeric or non-finite cells in an otherwise numerical sensor produce a validation message and are treated as missing. The original CSV is kept intact.

## Using the app

| Page | What to try |
| --- | --- |
| **Control Room** | Review original and current completeness, the latest recorded values, and trends from the dataset. Select a sensor name to open its analysis, or recover all sensors for the current method. |
| **Dataset Recovery** | Choose a sensor and a method, or choose **Compare methods** and select any two to four. Apply interpolation and open **Recovery Results** for signed differences, **Visualization** for the chart, and **Export** for the CSV. |
| **Live Simulator** | Start or step through chronological replay. Use **Trigger Failure** to schedule one, several consecutive, or randomly selected gaps for a sensor. Pause or resume, select playback speed and method, and inspect the rolling plot and recovery log. |
| **Live Manual Estimator** | Enter observations and gaps one at a time. The manual workspace has its own session state. |
| **Interpolation Laboratory** | Edit x/y points, choose methods and a target, and expand their calculations. For Newton, select a maximum of two to four equally spaced points. Enter a reference value or delete a recorded point and set the target to its x-position to see absolute errors. |
| **Recovery Heatmap** | Select the active dataset or already replayed rows. Filter sensors, choose a row window and method, and switch views. **After Recovery** computes any missing batch estimates for the selected dataset sensors and method, or displays estimates already made during replay. Select a cell to see its timestamp, value, estimate, and anchors. |

In **Accuracy**, choose methods, the holdout percentage, and the random seed. The defaults hide approximately 10% of eligible recorded readings with seed 42. MAE and RMSE use the same readings with finite estimates from every selected method. Expand **Held-out readings and errors** for individual predictions and absolute errors. CSV exports retain original row order, timestamp text, recorded values, and metadata. Unrecoverable readings remain blank.

Replay speed controls arrival in the browser, independently of the original sampling interval. Navigating away pauses playback. The simulator retains each estimate as first calculated, using only recorded values received by that step. Intentionally hidden readings can be evaluated against their originals. Unknown source gaps have no ground truth, and an edge gap without both anchors may remain pending at the end of playback.

## Live Sensor Reading Estimator

Open **Live Manual Estimator** to work independently of the active CSV. Choose a sensor, an interpolation method, and a time format. Enter a time and measurement with **Add Reading**, or enter just a time with **Mark Reading as Missing**. You can use decimal times or ISO date-times such as `2026-01-01 14:30`. Naive date-times use UTC. Each sensor keeps its own readings in the current browser session.

For a quick demo, add 25 at time 1 and 27 at time 2, then mark time 3 missing. The gap stays pending until you add 31 at time 4. Linear Interpolation then estimates 29 at time 3. The table and graph recalculate as you add readings or change methods. **Calculate Missing Values** also runs the calculation on demand.

Use **Edit readings** to correct a time or measurement, mark an entry missing, or remove it. **Download live readings CSV** exports the selected sensor's recorded and estimated values. **Reset Readings** clears the manual readings for all sensors in the session.

## Numerical methods

The app sorts data chronologically and converts timestamps to elapsed hours from the earliest time. Each missing reading is estimated using original known readings from the same sensor.

- **Linear interpolation** uses the closest known reading on either side of the gap. The formula is `y(x) = y₀ + ((x − x₀) / (x₁ − x₀)) × (y₁ − y₀)`. The code evaluates its equivalent weighted sum to reduce overflow risk.
- **Local Lagrange interpolation** starts with the bracketing pair and adds the nearest remaining originals, up to four points. For each anchor `i`, the basis `Lᵢ(x) = ∏ⱼ≠ᵢ (x − xⱼ) / (xᵢ − xⱼ)` is multiplied by its reading, giving `P(x) = Σᵢ yᵢ Lᵢ(x)`. Two, three, or four points give a polynomial of degree at most one, two, or three, respectively.
- **Newton Forward interpolation** uses forward finite differences from the earliest point in an evenly spaced group of original readings. **Newton Backward interpolation** uses backward finite differences from the latest point. Both use the same local point selection, so their estimates agree up to rounding when they use those points. The engine tries up to four points and reduces the degree when fewer equally spaced points span the gap. With two points, the polynomial is linear.
- **Accuracy** uses mean absolute error `MAE = Σ |actual − estimate| / n` and root mean squared error `RMSE = √(Σ (actual − estimate)² / n)`. Lower scores describe performance on this held-out sample.

Missing values outside the known range remain blank. Local polynomial estimates may overshoot during sudden changes or long gaps. Compare methods using the same held-out readings for the sensor you want to recover.

## Project files

- `app.py` runs the Streamlit interface and CSV downloads.
- `data_processing/` loads, validates, summarizes, and reconstructs sensor data.
- `numerical_methods/` implements the interpolation formulas.
- `evaluation/` computes reproducible held-out metrics.
- `visualization/` contains the Streamlit views, dashboard styling, Matplotlib graphs, and selectable recovery heatmap.
- `datasets/` contains the original IIoT CSV.
- `tests/` verifies numerical cases, replay, heatmap classification, shared recovery state, and CSV integrity.
