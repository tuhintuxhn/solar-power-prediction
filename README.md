The main problem is the Results table. It was pasted without Markdown formatting (tabs instead of `|` separators), so GitHub will show it as plain text and not as a table. I also fixed a few smaller things:

- **Credit for your teammates:** the original minor project was made by five people, but the Authors section named only you. It now credits the original team and says the extension is yours.
- **Dataset note:** I added a line saying the data files are not included in the repo (they're in `.gitignore`), so visitors know to download them.
- **Run section:** it now includes the simulator command too.
- **Extra plot:** I linked `timeseries.png` as well.
- **Coefficients note:** I added a short line explaining the collinearity point, since someone reading the repo may wonder about the temperature coefficients.

Here is the corrected README. Replace the whole file with it:

````markdown
# Solar Power Prediction using Linear Regression

Predicts the AC power output of a solar plant from weather-sensor data
(irradiation, ambient temperature, module temperature, time of day) using
**Linear Regression** in Python, evaluated with **MAE, RMSE and R²**.

Extended from the B.Tech minor project *"Renewable Energy Prediction (Solar/Wind) using Python"*
(Dr. B.C. Roy Engineering College, Durgapur, 2024-25), which originally used a formula-based
simulator. This version uses real plant data and a trained ML model.

## Repository structure
- `simulator/solar_simulator.py` – **Version 1:** original minor-project code (formula-based weekly energy simulator with random sunlight hours).
- `solar_prediction.py` – **Version 2:** extension using real plant data and Linear Regression.

## Dataset
[Solar Power Generation Data (Kaggle)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) – Plant 1, India, 15-minute readings over ~34 days.

The data files are not included in this repository. Download them and place these two files in `data/`:
- `Plant_1_Generation_Data.csv`
- `Plant_1_Weather_Sensor_Data.csv`

## Method
1. Merge generation and weather data on timestamp; sum inverter outputs to plant-level AC power.
2. Keep daytime rows only (irradiation > 0).
3. Chronological 80/20 train/test split (train on earlier days, test on later days – no data leakage).
4. Fit `LinearRegression` on: irradiation, ambient temp, module temp, hour of day.
5. Report MAE, RMSE, R² on train and test sets; save plots.

## Run
```bash
pip install -r requirements.txt

# Version 1: original simulator
python simulator/solar_simulator.py

# Version 2: prediction model (needs the dataset in data/)
python solar_prediction.py
```
Outputs go to `results/` (`metrics.csv`, `actual_vs_predicted.png`, `timeseries.png`).

## Results

| Set   | MAE (kW) | RMSE (kW) | R²    |
|-------|----------|-----------|-------|
| Train | 688.66   | 1016.73   | 0.985 |
| Test  | 792.42   | 1021.82   | 0.982 |

Irradiation is by far the strongest predictor (coefficient ≈ 26,324). Ambient and module
temperature are highly correlated with each other, so their individual coefficients
should not be interpreted separately.

![Actual vs predicted](results/actual_vs_predicted.png)

![Time series, last 3 test days](results/timeseries.png)

## Limitations / future work
- Only ~34 days of data, so seasonal effects are not captured.
- Linear model; irradiation-power is near-linear, but Random Forest / Gradient Boosting could be compared.
- Wind power prediction (wind speed, air density) is a planned extension.

## Authors
- **Extension (Version 2, ML model):** Tuhin Das – B.Tech Electrical Engineering, Dr.B.C. Roy Engineering College(BCREC)Durgapur
- **Original minor project (Version 1):** Vikash Kumar Burnwal, Tuhin Das, Tripana Ghosh, Uday Shankar Pridarshi, Tanzeem Hassan, under the supervision of Dr. Shibendu Mahata at Dr.B.C. Roy Engineering College(BCREC)Durgapur
