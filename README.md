# Would My Model Have Caught 2008?

A mortgage credit-loss (CECL / IFRS 9) and stress-testing engine on real Freddie Mac loans,
judged against two real crises: freeze the model at December 2006 and December 2019, then compare
its reserves with what those exact loans went on to lose.

**The answer is no, and mostly not because the economy was a surprise.** Even when given the true path of house
prices and unemployment, the model missed most of the loss, because loss per default behaved like nothing in its history.

**[Live dashboard](https://mortgage-credit-loss.streamlit.app/)** | [Model document](docs/model_document.pdf) | [Validation report](docs/validation_report.pdf)

**Refitting every year did not save it.** The reserve stayed far below the coming losses until the crisis had passed its worst,
then stayed far above them. A simple early-warning overlay reacted faster, but still too late for 2007.

![From reserve to actual loss](docs/figures/gap.png)

![Reserve and loss by freeze year](docs/figures/walkforward.png)

## Headline results

<!-- results:start -->
### Test A: 2008 crisis (frozen 2006Q4, outcomes 2007Q1-2011Q4)

Book: 188,307 sampled loans, $26.7bn balance. Trained on 3,237,628 loan-quarters with 5,928 defaults.

| Run | Defaults | Default rate | Loss | Loss rate |
|---|---:|---:|---:|---:|
| R1 Historical average | 4,019 | 2.13% | $20.0M | 0.075% |
| R2 Model, flat forecast | 5,786 | 3.07% | $19.2M | 0.072% |
| R3 Model, actual macro path | 8,514 | 4.52% | $47.5M | 0.178% |
| R3 with structural LGD (added after seeing Test A) | 8,514 | 4.52% | $97.2M | 0.364% |
| **Actual** | 12,884 | 6.84% | $530.6M | 1.989% |

Gap (actual minus R2): $511.4M, of which forecast error $28.3M (6%) and model error $483.1M (94%). Model error splits into defaults $39.2M and loss given default $443.9M.

### Test B: COVID (frozen 2019Q4, outcomes 2020Q1-2024Q4)

Book: 316,812 sampled loans, $57.6bn balance. Trained on 16,325,448 loan-quarters with 44,923 defaults.

| Run | Defaults | Default rate | Loss | Loss rate |
|---|---:|---:|---:|---:|
| R1 Historical average | 11,671 | 3.68% | $406.7M | 0.706% |
| R2 Model, flat forecast | 8,251 | 2.60% | $134.1M | 0.233% |
| R3 Model, actual macro path | 6,909 | 2.18% | $96.0M | 0.166% |
| R3 with structural LGD (added after seeing Test A) | 6,909 | 2.18% | $64.9M | 0.113% |
| **Actual** | 15,468 | 4.88% | $8.2M | 0.014% |

Gap (actual minus R2): -$126.0M, of which forecast error -$38.2M (30%) and model error -$87.8M (70%). Model error splits into defaults $136.5M and loss given default -$224.3M.

### Every year from 2004 to 2019

The same model, refitted at each year-end and compared with the next five years of losses.

| Frozen at end of | Reserve | Actual loss | Reserve / actual |
|---|---:|---:|---:|
| 2004 | $7.5M | $71.6M | 0.10x |
| 2005 | $13.8M | $211.3M | 0.07x |
| 2006 | $19.2M | $530.6M | 0.04x |
| 2007 | $40.7M | $869.2M | 0.05x |
| 2008 | $108.9M | $925.0M | 0.12x |
| 2009 | $286.1M | $609.2M | 0.47x |
| 2010 | $433.7M | $381.9M | 1.14x |
| 2011 | $461.3M | $222.6M | 2.07x |
| 2012 | $392.5M | $124.4M | 3.16x |
| 2013 | $246.0M | $82.3M | 2.99x |
| 2014 | $228.6M | $55.5M | 4.12x |
| 2015 | $194.3M | $38.0M | 5.11x |
| 2016 | $163.3M | $25.5M | 6.42x |
| 2017 | $154.2M | $17.2M | 8.94x |
| 2018 | $130.0M | $11.5M | 11.29x |
| 2019 | $134.1M | $8.2M | 16.45x |

### Early-warning overlay on the model frozen in 2006

| At end of | Frozen model | With overlay | Refitted model | Actual loss |
|---|---:|---:|---:|---:|
| 2006 | $19.2M | $24.5M | $19.2M | $530.6M |
| 2007 | $32.1M | $48.5M | $40.7M | $869.2M |
| 2008 | $66.4M | $257.9M | $108.9M | $925.0M |
| 2009 | $94.6M | $473.0M | $286.1M | $609.2M |
| 2010 | $103.9M | $490.7M | $433.7M | $381.9M |
| 2011 | $125.2M | $501.2M | $461.3M | $222.6M |

### Reserves

| Book | Balance | CECL reserve | IFRS 9 reserve |
|---|---:|---:|---:|
| 2006Q4 | $26.7bn | $19.5M (0.07%) | $7.7M (0.03%) |
| 2019Q4 | $57.6bn | $146.0M (0.25%) | $70.0M (0.12%) |
| 2025Q4 | $77.6bn | $104.1M (0.13%) | $51.0M (0.07%) |

### Fed 2026 stress test, 2025Q4 book, 2026Q1-2029Q1

| Scenario | Default rate | Loss | Loss rate |
|---|---:|---:|---:|
| Baseline | 2.43% | $76.7M | 0.099% |
| Severely adverse | 5.66% | $631.3M | 0.813% |

### Ranking power, one quarter ahead, out of time

| Test | Loans | Loan-quarters | Defaults | AUC logit | AUC LightGBM |
|---|---|---:|---:|---:|---:|
| A | All | 4,619,339 | 23,768 | 0.961 | 0.957 |
| A | Up to date | 4,536,269 | 4,691 | 0.827 | 0.816 |
| B | All | 5,479,211 | 19,238 | 0.914 | 0.901 |
| B | Up to date | 5,428,551 | 7,613 | 0.790 | 0.756 |
<!-- results:end -->

Loan-level data is not in this repository. In the published tables, actual outcomes that rest on fewer than 10 loans
are left blank and group losses are rounded to $1,000.
Losses are undiscounted. "Actual" is the full disclosed loss, observed to June 2026, on book loans that first
defaulted inside the window. Dollar figures describe the sampled book, not Freddie Mac's portfolio.

## Getting the loan data

The loan files need a free personal registration and may not be redistributed.

1. Register at [Clarity Data Intelligence](https://claritydownload.fmapps.freddiemac.com/CRT/) and accept the terms.
2. In Data Download, get the **sample** files `sample_1999.zip` to the latest year.
3. Put the zips, unextracted, in `data/raw/freddie/`.

## How to run

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                      # unit tests, no data needed
.venv\Scripts\python scripts/download_macro.py      # FRED series and Fed scenarios
.venv\Scripts\python scripts/build_panel.py         # loans -> DQ gate -> loan-quarter panel
.venv\Scripts\python scripts/run_backtests.py       # Tests A and B
.venv\Scripts\python scripts/run_walkforward.py     # every year-end 2004-2019, about 30 minutes
.venv\Scripts\python scripts/run_overlay.py         # early-warning triggers and overlay
.venv\Scripts\python scripts/run_validation.py      # out-of-time AUC, calibration, PSI
.venv\Scripts\python scripts/run_reserves.py        # CECL and IFRS 9
.venv\Scripts\python scripts/run_stress.py          # Fed scenarios
.venv\Scripts\python scripts/data_facts.py          # counts quoted in the reports
.venv\Scripts\python scripts/build_reports.py       # docs/ and findings.csv
.venv\Scripts\python scripts/update_readme.py       # refresh the tables above
.venv\Scripts\python -m streamlit run app.py        # dashboard, needs only data/derived
```

`build_panel.py` writes `data/derived/dq_report.csv` and `data/derived/panel_reconciliation.csv`.

## Data sources

| Data | Source |
|---|---|
| Loans | Freddie Mac Single-Family Loan-Level Dataset, sample files (50,000 loans per full origination year) |
| State house prices, unemployment | FHFA all-transactions HPI and BLS unemployment rates, via FRED |
| National series | `UNRATE`, `USSTHPI`, `CSUSHPINSA`, `MORTGAGE30US`, `DGS10`, via FRED |
| Stress scenarios | Federal Reserve 2026 final baseline and severely adverse scenarios |

## Limitations known so far

- **Mostly prime, conforming loans.** The worst 2008 losses were in subprime and private-label loans,
  so this book understates the crisis.
- **Fixed-rate, fully amortising, full-documentation loans only.** The standard dataset leaves out ARMs,
  interest-only, low-documentation and government-insured loans.
- **The sample is not a portfolio.** It draws 50,000 loans from every full year whatever that year's volume,
  so dollar totals need vintage weights before they describe Freddie Mac's book.
- **Weak response to unemployment.** The reserve reacts strongly to house prices and hardly at all to unemployment.
- **Self-validated.** The same author built and validated the model; a bank would need an independent validator.
- **The gap split depends on order.** Macro path is swapped first, then the model; another order would share
  the interaction differently.
- **Undisclosed losses count as zero** in "Actual" (loans settled for defects), so actual losses are slightly understated.
- **Recent defaults may still lose money.** Some Test B defaults are unresolved, so its actual loss can still rise.
- **Revised macro data.** History is as published today, not as it was seen in 2006 or 2019.
- **Territories** (PR, GU, VI) use national house prices and unemployment.
- **Mark-to-market LTV** moves each home with its state index, so it misses local and property-level differences.

Loan-level data is never committed. This is a non-commercial research project.
