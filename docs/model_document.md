# Mortgage credit-loss engine: model document

## 1. Purpose and scope

This model estimates expected credit losses on US residential mortgages. It produces lifetime losses for CECL (ASC 326), staged losses for IFRS 9, and stressed losses under Federal Reserve scenarios. Its main purpose is a test: if the model had been frozen before each of the last two crises, how close would its reserve have come to the losses that followed?

**The short answer.** Frozen in December 2006, the model reserved $19.2M for the next five years on a $26.7bn book. Loans that defaulted in those five years lost $530.6M. Frozen in December 2019, it expected $134.1M and the outcome was $8.2M.

**Intended use.** Research and education. The model is not approved for setting reserves, pricing or capital. Section 9 lists the restrictions.

## 2. Data

**Loans.** Freddie Mac Single-Family Loan-Level Dataset, sample files, originations from 1999 to June 2026 with performance to June 2026: 1,375,000 loans and 76,002,480 loan-months. The standard dataset holds fully amortising, fixed-rate, full-documentation loans. It leaves out adjustable-rate, interest-only, low-documentation and government-insured loans.

**Macro.** State house prices (FHFA all-transactions index), state unemployment (BLS) and the national 30-year mortgage rate, all from FRED and averaged to quarters. Puerto Rico, Guam and the Virgin Islands use national series.

**Loan-quarter panel.** Monthly records are reduced to one row per loan per quarter-end, 24,114,664 rows. A loan leaves the panel at its first default, payoff or other exit. Of 67,576 first defaults in the raw files, 67,556 appear in the panel; the other 20 had no usable earlier quarter-end.

**Data-quality gate.** Every build runs 23 checks on each origination year and stops on a failure. No check failed. The unit tests plant 18 kinds of fault and confirm each one is caught.

**A placeholder found in the data.** 299 loans have a credit score of exactly 300 and only 1 has 301. The user guide does not describe this. The pattern points to a placeholder, so the model treats scores of 300 or below as missing.

## 3. Definitions

| Term | Definition |
|---|---|
| Default | First month 90 or more days past due, or REO acquisition, or zero-balance code 02 (third-party sale), 03 (short sale or charge-off), 09 (REO disposition) or 15 (whole loan sale). First default only. |
| Prepayment | Zero-balance code 01 with no earlier default. A competing risk, not censoring. |
| Censored | Code 16 (reperforming securitisation), code 96 (defect), or the end of the data. |
| Mark-to-market LTV | Current balance / (original value x state HPI now / state HPI at origination). |
| Loss | Freddie Mac's Actual Loss: balance removed + net sale proceeds + delinquent interest + expenses + recoveries, with proceeds and recoveries stored as negatives. |
| Exposure at default | Scheduled balance. Accrued interest and costs are inside the loss, so they are not counted twice. |

## 4. Probability of default and prepayment

### 4.1 Form

A live loan is current, 30 days late or 60 days late. Each quarter it moves to one of five outcomes: current, 30 days, 60 days, default or prepay. Two multinomial logits give the probabilities, one for current loans and one for late loans.

Late loans default far more often than current ones, so payment status matters more than any other input. A model that simply held status fixed could not be projected for years. Making status a state solves this, and the lifetime probability follows by multiplying transitions:

    S(t) = S(t-1) x (1 - h_default(t) - h_prepay(t))
    marginal PD(t) = S(t-1) x h_default(t)

**Why prepayment competes with default.** A loan that has paid off can no longer default. Treating payoffs as censoring would assume those loans were still at risk and overstate lifetime losses.

### 4.2 Inputs

Credit score, mark-to-market LTV, loan age and refinance incentive enter as straight-line segments, so the slope can differ across the range. Others are DTI, occupancy, purpose, channel, first-time buyer, number of borrowers, mortgage insurance, term, loan size and the relief-refinance flag, with separate flags for missing score and missing DTI. Macro inputs are the four-quarter change in state unemployment and in state house prices, known at the start of the quarter being predicted.

### 4.3 Estimation

Fitting on every row is unnecessary because most rows are current loans staying current. The model uses all rare outcomes and a fixed fraction of common ones. In a multinomial logit this moves only the intercepts, by the log of the sampling rate, and the fit corrects for it. The draw is a fixed function of loan number and quarter, so results repeat exactly. The estimator is Newton's method; a unit test matches it to statsmodels.

### 4.4 Do the coefficients make sense?

Effect on the log-odds that a current loan defaults next quarter, relative to staying current (standard error in brackets):

| Input | Unit | Frozen 2006Q4 | Frozen 2019Q4 |
|---|---:|---:|---:|
| Credit score below 660 | +100 points | -1.19 (0.11) | -0.83 (0.06) |
| Credit score 660-740 | +100 points | -1.74 (0.14) | -1.07 (0.05) |
| LTV between 60 and 80 | +10 points | +0.42 (0.07) | +0.40 (0.02) |
| LTV above 80 | +10 points | +0.35 (0.12) | +0.30 (0.01) |
| DTI | +10 points | +0.13 (0.03) | +0.16 (0.01) |
| Single borrower | yes | +0.71 (0.06) | +0.65 (0.02) |
| Cash-out refinance | yes | +0.45 (0.08) | +0.35 (0.03) |
| Unemployment, 4-quarter change | +1 point | +0.19 (0.04) | +0.17 (0.01) |
| House prices, 4-quarter change | +10% | -0.21 (0.07) | -0.32 (0.02) |

Every sign is as expected: risk falls with credit score and rising house prices, and rises with LTV, debt burden and unemployment. Standard errors assume independent rows. The same loan appears in many quarters, so true uncertainty is larger.

## 5. Loss given default and exposure

### 5.1 Champion

Many loans that reach 90 days late recover without loss. LGD is therefore the probability of liquidation times severity on liquidation. The first is a logit and the second a fractional logit on severity capped at 200% of balance. Inputs are LTV at default, judicial foreclosure state, mortgage insurance, investor property and loan size.

Only defaults at least 8 quarters old at the freeze date are used, and only outcomes known by then. A liquidation after the freeze date counts as not liquidated. The 2006 model learns from 3,873 defaults with 962 liquidations, the 2019 model from 40,803 with 18,221.

The 2006 severity model has a slope of -0.03 on LTV above 80, meaning almost no effect. Before 2007 nearly all defaulted loans above 80% LTV carried mortgage insurance, which hid the effect. The 2019 slope is +0.07.

### 5.2 Structural challenger

This version replaces the severity curve with an identity: severity = 1 + costs - proceeds ratio / LTV - insurance recovery, floored at zero. From data to 2006 costs are 15% of balance and net proceeds 66% of the index-implied home value; from data to 2019, 19% and 57%. It was **added after the 2006 result was known**, so it is reported beside the headline and never as the headline.

### 5.3 Exposure

The level-payment balance at the start of the default quarter, from the current balance, note rate and remaining term.

## 6. Expected credit loss

Expected loss is the sum over quarters of marginal PD x LGD x balance.

**CECL.** Lifetime losses, undiscounted, on every loan that has not defaulted. The forecast covers 8 quarters, returns in a straight line to each state's long-run average over 4 quarters, then stays there. Long-run averages use only data to the reserve date. Mortgage rates are held flat.

**IFRS 9.** Losses are discounted at the note rate. Stage 1 holds 12-month losses and stage 2 lifetime losses. A loan enters stage 2 at 30 days past due, or when its 12-month PD is at least 2.5 times the level expected at origination for a loan of that age. Stage 3 is 90 or more days past due.

**Scenarios.** Base (60%): prices and unemployment flat. Upside (20%): each state's average price growth. Downside (20%): prices -20% and unemployment +4 points over 8 quarters. The weights are judgement, set before any reserve was calculated.

| Book | Balance | CECL reserve | CECL / balance | IFRS 9 reserve | IFRS 9 / balance |
|---|---:|---:|---:|---:|---:|
| 2006Q4 | $26.7bn | $19.5M | 0.073% | $7.7M | 0.029% |
| 2019Q4 | $57.6bn | $146.0M | 0.253% | $70.0M | 0.121% |
| 2025Q4 | $77.6bn | $104.1M | 0.134% | $51.0M | 0.065% |

| Book | Stage | Loans | Balance | Reserve | Coverage |
|---|---:|---:|---:|---:|---:|
| 2006Q4 | 1 | 185,617 | $26.3bn | $3.1M | 0.012% |
| 2006Q4 | 2 | 2,690 | $338.5M | $2.3M | 0.679% |
| 2006Q4 | 3 | 700 | $79.4M | $2.3M | 2.896% |
| 2019Q4 | 1 | 313,713 | $57.1bn | $26.8M | 0.047% |
| 2019Q4 | 2 | 3,099 | $519.1M | $13.9M | 2.671% |
| 2019Q4 | 3 | 1,722 | $286.8M | $29.3M | 10.231% |
| 2025Q4 | 1 | 326,521 | $76.9bn | $21.4M | 0.028% |
| 2025Q4 | 2 | 3,383 | $751.7M | $10.2M | 1.358% |
| 2025Q4 | 3 | 2,189 | $542.0M | $19.4M | 3.578% |

Two results stand out. The 2006 downside gives lifetime losses of $70.1M, only 13% of what the loans defaulting in 2007-2011 actually lost. A harsher scenario does not repair a model whose LGD barely responds to it. And IFRS 9 is lower than CECL at each date, mainly because it counts only 12 months of losses on healthy loans.

![Sensitivity](figures/sensitivity.png)

## 7. Outcomes analysis

### 7.1 Design

The model is frozen at date T. It is trained only on outcomes observed by T, then projects five years for every loan active at T. A row dated T has an outcome in T+1, so training filters on the outcome date. A unit test deletes all data after T and confirms the training set does not change.

- **R1** applies one historical default, prepayment and loss rate to every loan.
- **R2** holds house prices, unemployment and mortgage rates flat, which could have been assumed at the time.
- **R3** feeds in the economy that actually happened.

R2 to R3 is forecast error. R3 to actual is model error. Applying the model's LGD to the loans that really defaulted splits model error into a default part and an LGD part. The split depends on this order. Losses are undiscounted. "Actual" is the full disclosed loss, observed to June 2026, on loans that first defaulted inside the window.

### 7.2 Test A: 2008

188,307 loans, $26.7bn, outcomes 2007Q1-2011Q4. Trained on 3,237,628 loan-quarters with 5,928 defaults.

| Run | Defaults | Default rate | Loss | Loss rate | Multiple of actual |
|---|---:|---:|---:|---:|---:|
| R1 Historical average | 4,019 | 2.13% | $20.0M | 0.075% | 0.04x |
| R2 Model, flat forecast | 5,786 | 3.07% | $19.2M | 0.072% | 0.04x |
| R2 variant, trend house prices | 4,585 | 2.44% | $9.5M | 0.036% | 0.02x |
| R3 Model, actual economy | 8,514 | 4.52% | $47.5M | 0.178% | 0.09x |
| R2 with structural LGD* | 5,786 | 3.07% | $20.8M | 0.078% | 0.04x |
| R3 with structural LGD* | 8,514 | 4.52% | $97.2M | 0.364% | 0.18x |
| Actual | 12,884 | 6.84% | $530.6M | 1.989% | 1.00x |

\* Added after the result was known.

The gap (actual minus R2) is $511.4M. Forecast error is $28.3M (6%) and model error is $483.1M (94%). Model error splits into $39.2M from the number and mix of defaults and $443.9M from loss given default. The sampling standard error of the actual loss is $8.1M, so chance cannot explain the gap.

![Gap](figures/gap.png)

**What went wrong.** The model expected 28% of defaulted loans to be liquidated and 55% were. It expected severity of 15% and saw 50%. Defaults were wrong by a factor of 1.5 even with the actual economy, and LGD by a factor of 6.

**Which loans.** Loans made in 2006 defaulted at 11.3% (41,526 loans) against 5.5% in R3. Loans made in 2003 defaulted at 3.0% (33,696 loans) against 2.8%. The model misses mainly the boom years, which suggests weaker lending that its inputs do not capture. The 2007 originations are not in the book because they did not exist at the freeze date.

### 7.3 Test B: COVID

316,812 loans, $57.6bn, outcomes 2020Q1-2024Q4. Trained on 16,325,448 loan-quarters with 44,923 defaults.

| Run | Defaults | Default rate | Loss | Loss rate | Multiple of actual |
|---|---:|---:|---:|---:|---:|
| R1 Historical average | 11,671 | 3.68% | $406.7M | 0.706% | 49.88x |
| R2 Model, flat forecast | 8,251 | 2.60% | $134.1M | 0.233% | 16.45x |
| R2 variant, trend house prices | 6,327 | 2.00% | $81.8M | 0.142% | 10.03x |
| R3 Model, actual economy | 6,909 | 2.18% | $96.0M | 0.166% | 11.77x |
| R2 with structural LGD* | 8,251 | 2.60% | $100.1M | 0.174% | 12.28x |
| R3 with structural LGD* | 6,909 | 2.18% | $64.9M | 0.113% | 7.96x |
| Actual | 15,468 | 4.88% | $8.2M | 0.014% | 1.00x |

\* Added after the Test A result was known.

The gap (actual minus R2) is -$126.0M. Forecast error is -$38.2M (30%) and model error is -$87.8M (70%). Model error splits into $136.5M from the number and mix of defaults and -$224.3M from loss given default.

Here the two parts of model error have opposite signs. Defaults were 2.2 times the R3 forecast, yet only 395 of 15,468 were liquidated by June 2026 (2.6%, against 25% expected). Payment pauses turned missed payments into cures, and rising prices let borrowers sell or refinance. 6,651 of the defaults carried a forbearance or disaster flag. Some loans are still unresolved, so the final loss can rise.

Feeding in the actual economy lowered expected losses instead of raising them: the model weighs rising house prices and heavy refinancing more than the brief unemployment spike.

![Defaults](figures/defaults.png)

### 7.4 Every year from 2004 to 2019

The unchanged model is refitted at every year-end from 2004 to 2019 and its reserve compared with the next five years. A reserve counts as in range between half and twice the actual loss; that rule was set before the runs, when only the 2006 and 2019 results were known.

| Frozen at end of | Loans | Reserve | With actual economy | Actual five-year loss | Reserve / actual |
|---|---:|---:|---:|---:|---:|
| 2004 | 129,932 | $7.5M | $5.1M | $71.6M | 0.10x |
| 2005 | 157,753 | $13.8M | $24.4M | $211.3M | 0.07x |
| 2006 | 188,307 | $19.2M | $47.5M | $530.6M | 0.04x |
| 2007 | 218,991 | $40.7M | $86.6M | $869.2M | 0.05x |
| 2008 | 245,536 | $108.9M | $189.3M | $925.0M | 0.12x |
| 2009 | 240,446 | $286.1M | $402.2M | $609.2M | 0.47x |
| 2010 | 237,353 | $433.7M | $511.5M | $381.9M | 1.14x |
| 2011 | 242,180 | $461.3M | $321.7M | $222.6M | 2.07x |
| 2012 | 228,263 | $392.5M | $196.8M | $124.4M | 3.16x |
| 2013 | 228,046 | $246.0M | $138.5M | $82.3M | 2.99x |
| 2014 | 250,002 | $228.6M | $125.8M | $55.5M | 4.12x |
| 2015 | 265,526 | $194.3M | $117.3M | $38.0M | 5.11x |
| 2016 | 273,465 | $163.3M | $107.5M | $25.5M | 6.42x |
| 2017 | 289,899 | $154.2M | $107.4M | $17.2M | 8.94x |
| 2018 | 309,231 | $130.0M | $105.6M | $11.5M | 11.29x |
| 2019 | 316,812 | $134.1M | $96.0M | $8.2M | 16.45x |

**The model would have caught 2008 only after it happened.** The reserve was below half of the loss at every freeze from 2004 to 2009. It was in range once, at the end of 2010, and more than twice the loss at every freeze from 2011. The one good year is where a rising reserve crosses falling losses, so it is not evidence of skill. The largest five-year loss followed 2008 ($925.0M), when the reserve was $108.9M.

**Learning was slow.** Applied to the loans that defaulted in 2007-2011, the 2006 model gives a loss rate of 4.2%, the 2010 model 15.1% and the 2019 model 20.3%. The outcome was 26.0%. A default must be eight quarters old before it trains the model, and the average keeps calm years in it.

**It was slow to let go.** The reserve stayed high while losses fell, and by 2019 it was 16 times the outcome. A reserve that is too low before a crisis and too high after it adds to the cycle.

Neighbouring years share loans and four of their five outcome years, so these are not 16 independent tests. Defaults from the latest years can still produce losses.

![Year by year](figures/walkforward.png)

### 7.5 Early warning and overlay

Six triggers watch a frozen model every quarter, using only what was known by then. When a trigger that measures size fires, the reserve is multiplied by the observed error, held between 0.2x and 5x. The rules were written after Tests A and B and the year-by-year test were known, but before this test was run, and were not changed afterwards.

| Trigger | First fired: Crisis (2006) | First fired: Calm (2012) | First fired: COVID (2019) | Quarters fired: calm |
|---|---:|---:|---:|---:|
| Defaults above 1.25x forecast, two quarters running | 2008Q4 | never | 2021Q4 | 0 of 21 |
| Loss per liquidation more than 25% off | 2007Q1 | 2016Q3 | 2021Q3 | 1 of 21 |
| Liquidation rate more than 25% off | 2006Q4 | never | 2019Q4 | 0 of 21 |
| Over 1% of balance above the training LTV range | 2007Q4 | never | never | 0 of 21 |
| Macro PSI above 0.25 | 2006Q4 | 2012Q4 | 2019Q4 | 21 of 21 |
| Over 10% of defaults in payment relief | never | 2017Q4 | 2020Q3 | 1 of 21 |

| Model frozen | Reserve at end of | Frozen model | Multiplier | With overlay | Refitted model | Actual loss |
|---|---:|---:|---:|---:|---:|---:|
| 2006 | 2006 | $19.2M | 1.28x | $24.5M | $19.2M | $530.6M |
| 2006 | 2007 | $32.1M | 1.51x | $48.5M | $40.7M | $869.2M |
| 2006 | 2008 | $66.4M | 3.88x | $257.9M | $108.9M | $925.0M |
| 2006 | 2009 | $94.6M | 5.00x | $473.0M | $286.1M | $609.2M |
| 2006 | 2010 | $103.9M | 4.72x | $490.7M | $433.7M | $381.9M |
| 2006 | 2011 | $125.2M | 4.00x | $501.2M | $461.3M | $222.6M |
| 2012 | 2012 | $392.5M | 1.00x | $392.5M | $392.5M | $124.4M |
| 2012 | 2013 | $250.2M | 1.00x | $250.2M | $246.0M | $82.3M |
| 2012 | 2014 | $219.4M | 1.00x | $219.4M | $228.6M | $55.5M |
| 2012 | 2015 | $178.0M | 1.00x | $178.0M | $194.3M | $38.0M |
| 2012 | 2016 | $142.7M | 1.22x | $174.5M | $163.3M | $25.5M |
| 2012 | 2017 | $123.0M | 1.00x | $123.0M | $154.2M | $17.2M |
| 2019 | 2019 | $134.1M | 0.41x | $54.6M | $134.1M | $8.2M |

**The overlay was faster than refitting, but not fast enough.** At the end of 2008 it covered 28% of the coming loss against 12% for a refitted model, and at the end of 2009 78% against 47%. At the end of 2007, before the worst losses, it covered only 6%. In 2010 and 2011 it overshot by more than refitting did.

**What gave warning.** The liquidation rate was already off at the freeze date. Loss per liquidation fired once in 2007Q1 and then in every quarter from 2007Q4; the LTV range fired from 2007Q4. The default count, the usual measure, fired only in 2008Q4.

**One trigger is useless as designed.** Macro PSI fired in 21 of 21 quarters of the calm period, so it cannot tell a crisis from a normal year. All loans in a state share one macro value, which makes its PSI large in any year.

**In calm years the overlay did little harm and no good.** It left a reserve that was already too high almost unchanged. The default trigger looks only for too many defaults, so it cannot release a reserve.

For COVID, only the freeze date can be scored, because later five-year outcomes are not complete. There the overlay cut the reserve to $54.6M, still 6.7 times the outcome.

## 8. Stress test

The book is every loan active at 2025Q4: 329,904 loans, $77.6bn. The Fed's 2026 scenarios run from 2026Q1 to 2029Q1. National paths are mapped to states with a beta: the slope of the state's four-quarter change on the national one, on history to 2025Q4.

| Model fitted on | Scenario | Default rate | Loss | Loss rate | Lifetime loss at start | Left after 13 quarters |
|---|---:|---:|---:|---:|---:|---:|
| all history | baseline | 2.43% | $76.7M | 0.099% | $108.3M | $31.6M |
| all history | severely adverse | 5.66% | $631.3M | 0.813% | $781.6M | $150.4M |
| without 2020Q2-2021Q4 | baseline | 1.89% | $84.9M | 0.109% | $127.9M | $43.0M |
| without 2020Q2-2021Q4 | severely adverse | 5.51% | $692.1M | 0.892% | $838.1M | $146.0M |

Fitted on all history, the severely adverse scenario costs $631.3M, or 0.813% of balance, against $76.7M (0.099%) in the baseline. Lifetime losses at the start are $673.3M higher, which is the reserve build a bank would take if it moved from one scenario to the other. Leaving out outcomes from 2020Q2 to 2021Q4, when payment pauses broke the link between delinquency and loss, gives 0.892%.

**Sanity check.** The 2006 book actually lost 1.99%. The stressed loss rate is 41% of that. The two are not like for like: the 2025 book has a different mix of loans and more home equity, and the scenario window is 13 quarters, not 20. But Test A also shows this kind of model understating a crisis, so the result should be read as a lower estimate and not as a worst case.

## 9. Limitations and use restrictions

- **The book understates the crisis.** Freddie Mac loans are conforming and mostly prime. The worst 2008 losses were in subprime and private-label loans.
- **The sample is not a portfolio.** 50,000 loans are drawn from each full year. Quote rates, not dollar totals.
- **Not for stress use as it stands.** Test A shows that LGD fails outside its training range.
- **Macro data are revised.** The model sees today's version of history, not the first release.
- **State averages hide local falls.** Mark-to-market LTV assumes each home moved with its state.
- **Junior liens are missing.** LTV uses the first mortgage only.
- **Cured loans carry no reserve.** The PD model covers loans that have never defaulted.
- **Modification costs and reperforming-loan sales** are outside the loss definition.
- **Recent COVID-era defaults** may still produce losses.

## 10. Implementation and testing

Python, Polars and NumPy. Unit tests cover parsing, planted data faults, look-ahead, probability conservation, the estimator, LGD timing, reversion and scenario mapping. The README lists the command behind each result. Loan-level data is never committed.

## 11. References

- FASB ASC Topic 326, *Financial Instruments: Credit Losses* (CECL).
- IFRS 9 *Financial Instruments*, section 5.5, impairment.
- Federal Reserve SR 26-2, FDIC and OCC, *Supervisory Guidance on Model Risk Management*, 17 April 2026. It supersedes SR 11-7 (2011).
- Freddie Mac, *Single-Family Loan-Level Dataset General User Guide*, Release 48, October 2026, and the July 2026 file layout.
- Federal Reserve, *2026 Stress Test Scenarios*, February 2026.
- FRED, Federal Reserve Bank of St. Louis: FHFA all-transactions house price indexes, BLS state unemployment rates, Freddie Mac 30-year mortgage rate.
