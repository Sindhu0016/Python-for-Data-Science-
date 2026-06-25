# EPA Fuel Economy Analysis (2008–2018)

Python data science project analyzing EPA fuel economy data (2008–2018) with pandas, matplotlib, and scikit-learn — EDA, trends, clustering, and predictive models.

Predictive modeling project using **EPA Green Vehicle Guide – Datafile3** from [fueleconomy.gov](https://www.fueleconomy.gov/feg/download.shtml).

## Project structure

| Path | Description |
|------|-------------|
| `data/green_guide_YYYY.txt` | Raw EPA Green Vehicle Guide files (2008–2018) |
| `data_utils.py` | Data loading and column harmonization |
| `run_full_analysis.py` | Runnable script for all three problems |
| `notebooks/fuel_economy_analysis.ipynb` | Interactive Jupyter notebook |
| `outputs/` | CSV summaries, plots, merged dataset |

## Setup

```bash
pip install -r requirements.txt
```

## Run analysis

```bash
python run_full_analysis.py
```

Or open `notebooks/fuel_economy_analysis.ipynb` in Jupyter.

## Data source

- **Download page:** https://www.fueleconomy.gov/feg/download.shtml (EPA Green Vehicle Guide → Datafile3)
- **Documentation:** https://www.fueleconomy.gov/feg/EPAGreenGuide/GreenVehicleGuideDocumentation.pdf

Data files were downloaded from:
`https://www.fueleconomy.gov/feg/EPAGreenGuide/txt/all_alpha_YY.txt` (YY = 08…18)

## Problems covered

1. **EDA** – samples, columns, duplicates, dtypes, missing values, unique values, grouping
2. **Visual analysis** – alternative fuels, MPG trends by class, SmartWay trends, MPG drivers
3. **Modeling** – merge datasets, K-Means clustering, SmartWay classification (LR vs DT), City MPG regression
