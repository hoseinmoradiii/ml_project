installation

```bash
# create virtual environment
python3 -m venv .venv

# activate virtual environment
source .venv/bin/activate

# install requirements
pip install -r ./requirements.txt

# start the application
python3 src/app.py

# run unit tests
python3 -m unittest discover -s tests -v
```

## Outputs

- Clean monthly/annual tables: `data/clean/*.parquet`
- Feature panels: `data/processed/panel_heading_monthly.parquet`, `data/processed/panel_industry_monthly.parquet`
- NerkhAra macro panel: `data/processed/macro_nerkhara_monthly.parquet` (USD populated for 1397-1402; EUR/Brent are NaN because NerkhAra does not publish that history for these Jalali years)
- Continuity audits: `reports/data_quality/hs_heading_continuity.csv`, `reports/data_quality/hs_code_continuity.csv`
