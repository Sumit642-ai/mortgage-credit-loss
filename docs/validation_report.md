# Validation report: mortgage credit-loss engine

## 1. Conclusion

**Not approved for reserves or stress testing without overlays. Approved for research and for ranking loans by default risk.**

The default model ranks loans well out of time. The loss model does not survive a change of regime. Frozen before 2008 it reserved 4% of the losses that followed; frozen before COVID it reserved 16 times them. There are 11 findings: 4 high, 5 medium and 2 low.

**Independence.** The same author built and validated this model. A bank would require independent challenge, so treat this report as a self-assessment.

**Framework.** The structure follows the components of validation in the interagency guidance SR 26-2 (April 2026), which replaced SR 11-7: conceptual soundness, outcomes analysis and ongoing monitoring.

## 2. Findings

| ID | Rating | Finding | Evidence | Remediation |
|---|---|---|---|---|
| F1 | High | Loss given default fails in a downturn | On the loans that really defaulted in 2007-2011 the model expects a loss of 4.2% of balance; the outcome was 26.0% (7,071 liquidations). This is 87% of the whole reserve gap. | Do not use the statistical LGD for stress or reserves without a documented downturn floor. Build a downturn LGD on crisis-era data and test it on a period it has not seen. |
| F2 | High | The model is used outside the range of its data | To 2006Q4 the panel holds 79 loan-quarters above 100% mark-to-market LTV, with 0 defaults. In 2007-2011 there were 159,097 with 4,581 defaults. Every prediction for underwater loans was an extrapolation. | Report the share of the book outside the training range with every run. Require an overlay when it is material. |
| F3 | High | Payment pauses are treated as failed loans | In 2020-2024 there were 15,468 defaults but only 395 liquidations; 6,651 defaults carried a forbearance or disaster flag. Expected losses were 16x the outcome. | Model forborne loans separately. Until then use a management overlay with an owner, a rationale and an expiry date. |
| F4 | High | Default counts are too low in both crises | With the actual economy the model finds 8,514 of 12,884 defaults in Test A and 6,909 of 15,468 in Test B. In 2020 the predicted quarterly rate was 0.52% against 1.04% (12,535 defaults). | Add origination-quality drivers for 2005-2007 vintages and test non-linear unemployment effects. Recalibrate each year. |
| F5 | Medium | Prepayments are over-predicted when rates fall and credit is tight | In Test A with the actual economy the model expects 137,125 payoffs; 98,426 happened. Loans that leave on paper cannot default, so losses are understated. | Add burnout and a lending-standards or refinance-eligibility driver. |
| F6 | Medium | Macro inputs drift far outside the training range | PSI on the 4-quarter house price change was 3.0 at the 2006Q4 freeze date, against a red threshold of 0.25, while credit score and DTI stayed green. | Make macro PSI a trigger for review. Stable borrower features alone gave false comfort. |
| F7 | Medium | Cured loans fall outside the default model | The model is built on loans that have never defaulted. At 2025Q4, 12,353 loans ($2.4bn) had defaulted before and were no longer 90 days late. They carry no reserve here. | Build a re-default model and hold these loans in stage 2. |
| F8 | Medium | The reserve barely responds to unemployment | One extra point of unemployment moves the 2025Q4 CECL reserve by +0.8%; house prices 10% lower move it by +91.8%. The input is a four-quarter change, so the effect fades after a year and reverses when unemployment returns to average. | Test the level of unemployment beside its change. Until then do not use the model for unemployment-led scenarios. |
| F9 | Medium | The sample is not a portfolio | The data holds 50,000 loans per full origination year whatever the year's volume, so dollar totals describe the sample only. | Apply origination-volume weights before quoting portfolio dollars. Rates within one origination year are unaffected. |
| F10 | Low | The relative stage 2 test does very little | The 2.5x PD ratio moves 0 loans at 2025Q4 beyond the 3,383 caught by the 30-day backstop. | Calibrate the threshold. A test that rarely fires before delinquency gives no early warning. |
| F11 | Low | Some losses are not disclosed | 400 liquidated loans in Test A have no published loss, mostly defect settlements, and count as zero. At average severity actual losses would be $564.1M, not $530.6M. | Keep reporting both figures. The conclusion does not change. |

## 3. Data quality

76,002,480 loan-months on 1,375,000 loans, 23 checks in each of 28 origination years, no failures. Checks with any exceptions:

| Check | Exceptions | Records | Share |
|---|---:|---:|---:|
| orig: FICO missing | 2,136 | 1,375,000 | 0.1553% |
| orig: LTV missing | 43 | 1,375,000 | 0.0031% |
| perf: first month before origination quarter | 10 | 1,374,984 | 0.0007% |
| perf: missing month inside a loan's history | 207 | 74,627,496 | 0.0003% |
| perf: impossible delinquency jump | 9,284 | 74,497,164 | 0.0125% |

Rebuilding the published loss from its components gave no difference above $1 on 19,681 loans. The panel keeps 67,556 of 67,576 raw defaults and 956,534 of 961,526 payoffs; most missing payoffs happened before a loan's first quarter-end.

The tolerances were set before the data was seen.

## 4. Conceptual soundness

**Supported.** Treating prepayment as a competing risk is right for a product where most loans end in payoff. Making delinquency a state is needed for multi-year projection. Coefficient signs are sensible in both fits. Splitting LGD into liquidation and severity reflects that most delinquent loans cure in normal times.

**Challenged.** The severity curve is purely statistical, so it learns no LTV effect when the data hides one (F1). LTV above 80 is one straight line extended far beyond the 2006 data (F2). No input captures falling lending standards, and the model misses the 2005 and 2006 originations most (F4).

## 5. Discrimination

Scored on every live loan-quarter in the five years after each freeze date.

### Test A, 2007-2011

| Period | Loan-quarters | Defaults | AUC logit | AUC LightGBM | KS logit | Predicted rate | Actual rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 4,619,339 | 23,768 | 0.961 | 0.957 | 0.799 | 0.460% | 0.515% |
| up to date | 4,536,269 | 4,691 | 0.827 | 0.816 | 0.506 | 0.134% | 0.103% |
| 30-60 days late | 83,070 | 19,077 | 0.789 | 0.719 | 0.464 | 18.243% | 22.965% |
| 2007 | 799,009 | 1,514 | 0.958 | 0.954 | 0.795 | 0.171% | 0.189% |
| 2008 | 916,391 | 3,423 | 0.959 | 0.956 | 0.791 | 0.280% | 0.374% |
| 2009 | 968,935 | 7,763 | 0.960 | 0.955 | 0.803 | 0.634% | 0.801% |
| 2010 | 971,020 | 6,428 | 0.960 | 0.956 | 0.809 | 0.649% | 0.662% |
| 2011 | 963,984 | 4,640 | 0.955 | 0.951 | 0.776 | 0.505% | 0.481% |

### Test B, 2020-2024

| Period | Loan-quarters | Defaults | AUC logit | AUC LightGBM | KS logit | Predicted rate | Actual rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 5,479,211 | 19,238 | 0.914 | 0.901 | 0.644 | 0.192% | 0.351% |
| up to date | 5,428,551 | 7,613 | 0.790 | 0.756 | 0.465 | 0.030% | 0.140% |
| 30-60 days late | 50,660 | 11,625 | 0.805 | 0.799 | 0.502 | 17.539% | 22.947% |
| 2020 | 1,209,130 | 12,535 | 0.795 | 0.821 | 0.509 | 0.520% | 1.037% |
| 2021 | 1,004,232 | 2,108 | 0.935 | 0.938 | 0.769 | 0.137% | 0.210% |
| 2022 | 976,978 | 1,221 | 0.924 | 0.923 | 0.728 | 0.053% | 0.125% |
| 2023 | 1,084,075 | 1,453 | 0.945 | 0.942 | 0.787 | 0.084% | 0.134% |
| 2024 | 1,204,796 | 1,921 | 0.948 | 0.948 | 0.777 | 0.117% | 0.159% |

**Read the overall AUC with care.** Loans already late are easy to rank and lift it. For loans that were up to date the logit scores 0.827 in Test A (4,536,269 loan-quarters, 4,691 defaults) and 0.790 in Test B (5,428,551, 7,613).

**Champion or challenger.** LightGBM scores 0.957 against 0.961 for the logit in Test A, and 0.901 against 0.914 in Test B. The more flexible model does not rank better in either test, and the logit is easier to explain, check and stress. The logit stays champion. LightGBM was not tuned, so this compares sensible defaults, not the best each method can do.

## 6. Calibration

This section predicts one quarter ahead with the economy known at the time, so it tests the PD model alone, without any long-range forecast.

![Calibration](figures/calibration.png)

### Test A

| Grade | Loan-quarters | Defaults | Predicted | Actual | Jeffreys |
|---|---:|---:|---:|---:|---:|
| 1 | 461,934 | 7 | 0.0039% | 0.0015% | Green |
| 2 | 461,934 | 23 | 0.0081% | 0.0050% | Green |
| 3 | 461,934 | 50 | 0.0130% | 0.0108% | Green |
| 4 | 461,934 | 93 | 0.0196% | 0.0201% | Green |
| 5 | 461,934 | 162 | 0.0293% | 0.0351% | Amber |
| 6 | 461,934 | 220 | 0.0441% | 0.0476% | Green |
| 7 | 461,934 | 423 | 0.0692% | 0.0916% | Red |
| 8 | 461,934 | 642 | 0.1167% | 0.1390% | Red |
| 9 | 461,934 | 1,177 | 0.2348% | 0.2548% | Red |
| 10 | 461,933 | 20,971 | 4.0622% | 4.5398% | Red |

### Test B

| Grade | Loan-quarters | Defaults | Predicted | Actual | Jeffreys |
|---|---:|---:|---:|---:|---:|
| 1 | 547,922 | 24 | 0.0012% | 0.0044% | Red |
| 2 | 547,921 | 60 | 0.0024% | 0.0110% | Red |
| 3 | 547,921 | 118 | 0.0037% | 0.0215% | Red |
| 4 | 547,921 | 195 | 0.0054% | 0.0356% | Red |
| 5 | 547,921 | 301 | 0.0078% | 0.0549% | Red |
| 6 | 547,921 | 437 | 0.0112% | 0.0798% | Red |
| 7 | 547,921 | 771 | 0.0166% | 0.1407% | Red |
| 8 | 547,921 | 1,232 | 0.0264% | 0.2248% | Red |
| 9 | 547,921 | 2,108 | 0.0492% | 0.3847% | Red |
| 10 | 547,921 | 13,992 | 1.7938% | 2.5537% | Red |

The Jeffreys test asks how likely the true default rate is to lie at or below the prediction; red means under 1%. Test A has 4 red grades and Test B 10. With samples this large, small misses are significant, and the test assumes independent defaults, which a crisis violates. Size matters more than colour here. In Test A the riskiest grade was predicted at 4.06% and came in at 4.54%, a modest miss. In Test B every grade is too low, a real failure of level.

**What a Jeffreys test adds to AUC.** AUC only measures order. A model can rank perfectly and still reserve half of what is needed.

## 7. Stability

PSI against current loans in the last two years of training. Amber from 0.10, red from 0.25.

### Test A

| Feature | 2006Q4 | 2007Q4 | 2008Q4 | 2009Q4 | 2010Q4 |
|---|---:|---:|---:|---:|---:|
| fico | 0.00 | 0.01 | 0.02 | 0.05 | 0.09 |
| dti | 0.00 | 0.01 | 0.02 | 0.01 | 0.01 |
| mtm_ltv | 0.01 | 0.05 | 0.23 | 0.36 | 0.36 |
| rate_incentive | 0.09 | 0.20 | 0.70 | 3.48 | 3.19 |
| unemp_chg_4q | 0.22 | 6.29 | 12.47 | 12.47 | 0.81 |
| hpi_chg_4q | 3.04 | 8.90 | 12.38 | 12.38 | 12.38 |

### Test B

| Feature | 2019Q4 | 2020Q4 | 2021Q4 | 2022Q4 | 2023Q4 |
|---|---:|---:|---:|---:|---:|
| fico | 0.03 | 0.04 | 0.04 | 0.03 | 0.04 |
| dti | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| mtm_ltv | 0.01 | 0.05 | 0.24 | 0.22 | 0.20 |
| rate_incentive | 0.66 | 2.99 | 0.78 | 4.17 | 3.42 |
| unemp_chg_4q | 1.66 | 11.79 | 9.56 | 0.57 | 5.24 |
| hpi_chg_4q | 0.87 | 1.82 | 12.47 | 7.70 | 0.45 |

Borrower quality barely moved while the macro inputs left their training range (F6). Macro features are shared by every loan in a state, so their PSI is naturally high and thresholds built for borrower features are strict. The direction is still informative.

## 8. Outcomes analysis

| Run | Defaults | Default rate | Loss | Loss rate | Multiple of actual |
|---|---:|---:|---:|---:|---:|
| R1 Historical average | 4,019 | 2.13% | $20.0M | 0.075% | 0.04x |
| R2 Model, flat forecast | 5,786 | 3.07% | $19.2M | 0.072% | 0.04x |
| R2 variant, trend house prices | 4,585 | 2.44% | $9.5M | 0.036% | 0.02x |
| R3 Model, actual economy | 8,514 | 4.52% | $47.5M | 0.178% | 0.09x |
| R2 with structural LGD* | 5,786 | 3.07% | $20.8M | 0.078% | 0.04x |
| R3 with structural LGD* | 8,514 | 4.52% | $97.2M | 0.364% | 0.18x |
| Actual | 12,884 | 6.84% | $530.6M | 1.989% | 1.00x |

The gap (actual minus R2) is $511.4M. Forecast error is $28.3M (6%) and model error is $483.1M (94%). Model error splits into $39.2M from the number and mix of defaults and $443.9M from loss given default.

| Run | Defaults | Default rate | Loss | Loss rate | Multiple of actual |
|---|---:|---:|---:|---:|---:|
| R1 Historical average | 11,671 | 3.68% | $406.7M | 0.706% | 49.88x |
| R2 Model, flat forecast | 8,251 | 2.60% | $134.1M | 0.233% | 16.45x |
| R2 variant, trend house prices | 6,327 | 2.00% | $81.8M | 0.142% | 10.03x |
| R3 Model, actual economy | 6,909 | 2.18% | $96.0M | 0.166% | 11.77x |
| R2 with structural LGD* | 8,251 | 2.60% | $100.1M | 0.174% | 12.28x |
| R3 with structural LGD* | 6,909 | 2.18% | $64.9M | 0.113% | 7.96x |
| Actual | 15,468 | 4.88% | $8.2M | 0.014% | 1.00x |

The gap (actual minus R2) is -$126.0M. Forecast error is -$38.2M (30%) and model error is -$87.8M (70%). Model error splits into $136.5M from the number and mix of defaults and -$224.3M from loss given default.

\* Structural LGD was added after Test A was known and is not independent evidence.

![Gap](figures/gap.png)

**Benchmark against no model.** In Test A the historical average gave $20.0M, slightly more than the model's $19.2M. For total losses the model added nothing over a constant rate. Its value was in ranking loans. In Test B the model ($134.1M) was closer than the average ($406.7M), though both were far too high.

## 9. Sensitivity

| Shock to the 2025Q4 base path | CECL reserve | Change |
|---|---:|---:|
| House prices +10% | $57.6M | -44.6% |
| Unemployment -1 pt | $103.5M | -0.5% |
| Unemployment +1 pt | $104.8M | +0.8% |
| House prices -10% | $199.6M | +91.8% |

Base reserve $104.1M. Lifetime losses are $66.5M in the upside and $363.0M in the downside.

## 10. Stress test review

| Model fitted on | Scenario | Default rate | Loss | Loss rate | Lifetime loss at start | Left after 13 quarters |
|---|---:|---:|---:|---:|---:|---:|
| all history | baseline | 2.43% | $76.7M | 0.099% | $108.3M | $31.6M |
| all history | severely adverse | 5.66% | $631.3M | 0.813% | $781.6M | $150.4M |
| without 2020Q2-2021Q4 | baseline | 1.89% | $84.9M | 0.109% | $127.9M | $43.0M |
| without 2020Q2-2021Q4 | severely adverse | 5.51% | $692.1M | 0.892% | $838.1M | $146.0M |

Fitted on all history, the severely adverse scenario costs $631.3M, or 0.813% of balance, against $76.7M (0.099%) in the baseline. Lifetime losses at the start are $673.3M higher, which is the reserve build a bank would take if it moved from one scenario to the other. Leaving out outcomes from 2020Q2 to 2021Q4, when payment pauses broke the link between delinquency and loss, gives 0.892%.

**Sanity check.** The 2006 book actually lost 1.99%. The stressed loss rate is 41% of that. The two are not like for like: the 2025 book has a different mix of loans and more home equity, and the scenario window is 13 quarters, not 20. But Test A also shows this kind of model understating a crisis, so the result should be read as a lower estimate and not as a worst case.

## 11. Ongoing monitoring

| Measure | Frequency | Trigger |
|---|---|---|
| Predicted and actual default rate by grade | Quarterly | Actual above 1.25x predicted for two quarters |
| Macro PSI | Quarterly | Above 0.25 |
| Share of balance above the training LTV range | Quarterly | Above 1% of balance |
| Liquidation rate and severity against model | Half-yearly | Outside +/- 25% |
| Share of defaults in forbearance | Monthly | Above 10% |
| Up-to-date-loan AUC | Yearly | Fall of more than 0.05 |

These triggers are proposals. They have not been back-tested.

## 12. References

- FASB ASC Topic 326, *Financial Instruments: Credit Losses* (CECL).
- IFRS 9 *Financial Instruments*, section 5.5, impairment.
- Federal Reserve SR 26-2, FDIC and OCC, *Supervisory Guidance on Model Risk Management*, 17 April 2026. It supersedes SR 11-7 (2011).
- Freddie Mac, *Single-Family Loan-Level Dataset General User Guide*, Release 48, October 2026, and the July 2026 file layout.
- Federal Reserve, *2026 Stress Test Scenarios*, February 2026.
- FRED, Federal Reserve Bank of St. Louis: FHFA all-transactions house price indexes, BLS state unemployment rates, Freddie Mac 30-year mortgage rate.
