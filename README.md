# ArteDrink | Team D

[Presentation and appendix](docs/ArteDrink_Team_D.pdf) · [KPI dictionary](docs/ArteDrink_KPI_dictionary.xlsx)

Should ArteDrink renew its Bryza and Monta 5L promotions? We propose testing both together for two weeks, then pausing them for seven. The first five weeks of the break capture delayed purchases. The last two give the sales team a comparison period.

## Run the dashboard offline

From this directory, run `python3 demo.py` (Windows users can run `py demo.py`). Use Python 3.11 or later. The browser opens automatically. If it doesn't, copy the local address printed in the terminal. Press Ctrl+C to stop.

The demo uses the bundled interface and aggregate results. It runs without extra packages or the original CSV files. Raw customer and invoice records are excluded.

## Follow the 5L example

Select the combined 5L promotion and change what the calculation includes. The estimates cover 23 wholesalers in Mohammedia.

| Scope | Annual net sales effect, MAD | 90% interval |
| --- | ---: | ---: |
| Promotion days | +37,400 | +21,100 to +55,500 |
| Include the following five weeks | +14,600 | −12,700 to +41,900 |
| Also include Sel Va 2L | −11,600 | −47,400 to +24,300 |

The final interval includes zero. Halving the promotion days gives a central estimate of +5,800 MAD per year, with a range from −12,100 to +23,700 MAD. Treat this as a pilot. Review combined sales after two cycles. These figures measure net sales including VAT. Costs were unavailable.

## Reproduce the analysis

The original data stays outside this repository. Supply a directory containing sales_rows.csv, invoice_head.csv, invoice_lines.csv, promo_details.csv and calendar_events.csv. Run the following in a fresh Python 3.11 virtual environment.

```sh
python -m pip install -r requirements.txt
python -m pytest tests/test_api.py -q
ARTE_DATA=/path/to/data python -m pytest -q
python run.py --data /path/to/data --rebuild
```

Install requirements-ml.txt before rebuilding to rerun the model comparison. The first TabICL run may download model weights. Use a working copy for rebuilds because they update results in place. Keep the generated work directory local.

The loader lives in src/data, promotion estimates in src/effects, forecast comparisons in src/model and dashboard endpoints in src/api. To rebuild the React interface, run `npm ci` then `npm run build` in ui with Node 22. Restart the demo to load changes.
