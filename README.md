# Bayesian marketing mix model for a multi-region meal-kit business

A hierarchical Bayesian marketing mix model (MMM) in plain PyMC. It estimates what five paid channels add to weekly orders in four Canadian regions, with diminishing returns, carry-over and partial pooling across regions, and turns the posterior into budget plans with ranges. The company (NorthPlate) is fictional and its orders and spend are simulated, so every estimate can be checked against the true effects stored by the simulator.

- **Live demo:** _link to be added_
- **Presentation:** _link to be added_

This repository holds the modelling code only: the data simulator, the model, the notebooks and their saved results.

## Contents

- [Model](#model)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Reproducing the results](#reproducing-the-results)
- [Data](#data)
- [Checks](#checks)
- [References](#references)

## Model

Expected orders of region `g` in week `t`:

```
orders[t, g]   = baseline[t, g] + Σ_c carry_over_c( (x / cost[g, c]) · half[g, c] / (half[g, c] + x) )
baseline[t, g] = trend_g(t) · exp(season(t) · γ) · exp(controls[t, g] · δ)
```

where `x` is the weekly spend of channel `c` in region `g`.

| Part | Form | Prior | Basis |
|---|---|---|---|
| Saturation | Hill curve with slope 1, written with two readable parameters: `cost` (dollars per order at low spend) and `half` (weekly spend at which a dollar brings half as much) | `half`: LogNormal, median 0.8 of the largest week per head, σ 0.8 | [12], [14], [15] |
| Cost per order | one per region and channel, partially pooled on the log scale | LogNormal(σ 1.0) around the blended cost of all channels; spread between regions HalfNormal(0.3) | [11], [13] |
| Carry-over | geometric, normalised, 8 weeks, one decay per channel, shared by regions | Beta(2, 6) | [15], [16], [17] |
| Trend | piecewise linear with 2 knots, one per region | HalfNormal scaled by the region's mean orders | [19] |
| Season | 4 yearly Fourier pairs, shared by regions, multiplicative | Normal(0, 0.3) | [18] |
| Controls | promotion discount, competitor promotions, search interest in the category, holidays, school breaks; multiplicative | Normal(0, 0.1) | [20] |
| Likelihood | Student-t (ν 4) on the square root of orders, one noise level per region | HalfNormal(1) | |

Spend is compared per head of population so that regions can share one curve shape per channel [11]. All priors on media effects are softened by 0.3: an order is expected to cost more, and saturation to come earlier, than the published starting values suggest. The published values and their sources are in `docs/published_priors.json`.

Inference: NUTS, 4 chains, 2,000 warm-up and 3,000 kept draws per chain, target acceptance 0.99. Fast point fits (`pm.find_MAP`) are used for model selection on the folds.

Budget plans follow the fixed-budget policy of Meridian, Robyn and PyMC-Marketing [22], [23], [24]: equal marginal return on profit under limits per budget, with the campaign calendar kept. Every plan is scored per posterior draw against today's plan, which gives three levels: very likely at least (5th percentile), expected (median) and if things go well (90th percentile).

## Results

Model selection ran in ten rounds on four time-ordered folds of 13 weeks, with one rule stated in advance: a richer part stays only if it lowers the validation loss by more than the noise of the folds. The last 26 weeks were held out and scored once.

| Check | Target | Result |
|---|---|---|
| Validation WAPE (folds) | below 6% and below the best simple forecast | 4.5% against 10.3% |
| Overfitting gap, validation against training loss | at most 1.0 | 0.33 |
| Test WAPE (26 unseen weeks) | below the best simple forecast | 4.3% against 8.7% |
| Convergence, every parameter | R-hat at most 1.01, at least 2,000 effective draws, no divergences | R-hat 1.001, 2,638 effective draws, 0 divergences |
| True effect inside the 90% posterior range | at least 16 of 20 region-channel budgets | 17 of 20; 5 of 5 channels nationally |

Loss is the mean Poisson deviance per region-week; WAPE is the sum of absolute errors over the sum of orders.

Recommended plan (same total budget, every budget within ±30% of today): expected gain of CAD 91,400 profit a year, 5th percentile CAD 72,200, 90th percentile CAD 106,000; CAD 105,000 under the simulator's true curves.

Known weak spot: the total effect of always-on paid search is the least certain estimate. Its posterior median is 27% below the truth, inside a wide 90% range.

## Repository layout

```
.
├── simulator/                  data generation
│   ├── fetch_external.py       downloads the real outside series (weather, prices, rates)
│   ├── calendar_rules.py       holidays, school breaks, dated events, promotions
│   └── generate_data.py        simulates orders and spend; writes the answer key
├── engine/                     the model as plain functions
│   ├── mmm_core.py             transformations, single-market model, fits, diagnostics, budget rule
│   ├── mmm_geo.py              several markets: pooling, scaling per head, panel design
│   ├── mealkit_mmm.py          the project model: controls on the baseline, loading, saved fits
│   └── check_mmm_*.py          smoke tests on generated data with a known truth
├── notebooks/
│   ├── 01_eda.ipynb            data, target choice, time-series checks, controls
│   ├── 02_experiments.ipynb    simple forecasts, ten rounds on time folds, overfitting gate
│   ├── 03_final_model.ipynb    final fit, convergence, test, production fit
│   ├── 04_results_and_budget.ipynb   returns, next-dollar returns, check against the truth, plans
│   └── src/                    the notebooks as cell scripts (the source of truth)
├── data/
│   ├── external/               real series as downloaded, with sources.json
│   ├── generated/              simulated weekly panel and campaign list
│   ├── model/                  modelling table written by 01_eda
│   ├── truth/                  answer key of the simulator
│   └── business_economics.json unit economics and the public figures they were sized from
├── docs/                       published priors and allocation guidance read by the notebooks
├── models/                     posterior draws of the production fit as plain arrays
├── results/                    one JSON of key figures per notebook
├── dev/
│   ├── build_notebook.py       builds and runs a notebook from its cell script
│   ├── fill_readings.py        updates the text cells of a notebook without running it
│   └── audit_numbers.py        checks rules, recomputes key figures, audits numbers in the notes
└── requirements.txt
```

## Getting started

Tested with Python 3.14 on Linux. All dependencies are pinned in `requirements.txt`.

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The notebooks can be read on GitHub as they are: they are committed with their outputs.

To use the saved production fit without sampling again:

```python
import sys
sys.path.insert(0, 'engine')
import mealkit_mmm as mk

posterior, saved = mk.load_fit('models', 'production_fit')
posterior['cost'].shape        # (draws, regions, channels): dollars per order at low spend
posterior['halfspend'].shape   # (draws, regions, channels): weekly spend at half strength
saved['form']                  # the chosen form: controls, knots, Fourier pairs, pooling
```

## Reproducing the results

Run from the repository root, in this order:

```bash
python simulator/fetch_external.py          # optional: downloads the real series again (needs network)
python simulator/generate_data.py           # writes data/generated and data/truth
python dev/build_notebook.py 01_eda
python dev/build_notebook.py 02_experiments
python dev/build_notebook.py 03_final_model
python dev/build_notebook.py 04_results_and_budget
python dev/audit_numbers.py
```

- The simulator is seeded: `generate_data.py` reproduces the committed panel byte for byte from the committed external series. Running `fetch_external.py` again can change the panel if a provider has revised a series.
- `build_notebook.py <name>` turns `notebooks/src/<name>.py` into `notebooks/<name>.ipynb` and executes it; add `norun` to build without executing.
- `01_eda` takes seconds and `04_results_and_budget` a few minutes. `02_experiments` and `03_final_model` fit and sample many models on 4 cores and are the slow ones, on the order of an hour or more each.
- Each notebook reads the results of the earlier ones from `results/`, and `04_results_and_budget` reads the saved fit from `models/`, so a single notebook can be rerun on its own.
- Sampler seeds are fixed, but MCMC draws can differ in the last digits between machines and library versions.

## Data

`data/generated/weekly_panel.csv` has one row per week and region: 230 weeks (2022-07-04 to 2026-11-23) by 4 regions, 920 rows.

| Columns | Content |
|---|---|
| `week`, `region`, `population` | keys and market size |
| `orders`, `sales`, `sessions`, `new_customers` | outcomes; weekly orders are the modelling target |
| `spend_*`, `impressions_*`, `clicks_*`, `creatives_*` | media facts for `search`, `social`, `video`, `influencer`, `blogs` |
| `lastclick_orders_*` | orders as an ad platform would report them on the last click |
| `promo_discount`, `price_index`, `competitor_promo_index`, `category_search_index` | company and market drivers |
| `holiday_days`, `school_break`, `event_*` | calendar and dated events |
| `temperature*`, `precipitation*`, `snowfall`, `food_cpi`, `usd_cad`, `oil_cad`, `policy_rate`, `unemployment_rate` | real outside series |

What is simulated and what is real:

- **Simulated:** orders, sales, spend and the media facts. No public dataset had several channels in several regions; the one candidate examined [6] had one channel with 76 to 93% of spend. The company is sized from public figures of Canadian companies [1], [2], [3], [4], [5]; see `data/business_economics.json`.
- **Real:** weather [7], the food price index [8], exchange and policy rates [9], the oil price and unemployment [10].
- **The simulator is not the model.** Its true curves have a slope other than 1 for video, the delay of blogs peaks a week after the spend, the response of search and social follows the season, and search spend follows demand. The model has to cope with a truth it does not match exactly.
- **Answer key.** `data/truth/` holds what every channel truly caused. No notebook opens it before the final check in `04_results_and_budget`.

## Checks

```bash
python engine/check_mmm_core.py     # smoke test of the single-market building blocks
python engine/check_mmm_geo.py      # smoke test of pooling across markets
python dev/audit_numbers.py         # rules, recomputed key figures, numbers quoted in the notes
```

`audit_numbers.py` checks that the stated rules hold (gates, convergence, plan limits), computes key figures again from the raw table and the saved draws, and searches every number written into a notebook's reading notes in that notebook's outputs. It ends with `problems: 0` on the committed state.

## References

1. Goodfood Market Corp. (2025). *Annual report 2025* (fiscal year of 52 weeks ended September 6, 2025). <https://cdn.makegoodfood.ca/images/investors/docs/2025/q4/GDFD_Q4_2025_Annual_Report_en.pdf>
2. Business Development Bank of Canada (n.d.). *What is an average marketing budget for a small business?* <https://www.bdc.ca/en/articles-tools/marketing-sales-export/marketing/what-average-marketing-budget-for-small-business>
3. Kits Eyecare Ltd. (2026, March 3). *Management's discussion and analysis of financial condition and results of operations for the year ended December 31, 2025*. <https://s206.q4cdn.com/869945739/files/doc_financials/2025/q4/FY25_KITS_MDA.pdf>
4. Roots Corporation (2026, April 9). *Roots reports strong fourth quarter and fiscal 2025 results* [press release]. Business Wire. <https://www.businesswire.com/news/home/20260409831884/en/Roots-Reports-Strong-Fourth-Quarter-and-Fiscal-2025-Results>
5. DAVIDsTEA Inc. (2026, April 29). *DAVIDsTEA returns to profitability in fiscal 2025, reports strong fourth quarter results* [press release]. Newsfile. <https://www.newsfilecorp.com/release/294800/DAVIDsTEA-Returns-to-Profitability-in-Fiscal-2025-Reports-Strong-Fourth-Quarter-Results>
6. Anderson, A. (2024). *Multi-region marketing mix modelling (MMM) dataset for several eCommerce brands* (Version 3) [data set]. figshare. <https://doi.org/10.6084/m9.figshare.25314841.v3>
7. Open-Meteo (n.d.). *Historical weather API*: daily temperature, precipitation and snowfall for six Canadian cities. <https://open-meteo.com/en/docs/historical-weather-api>
8. Statistics Canada (n.d.). *Table 18-10-0004-01, Consumer Price Index, monthly, not seasonally adjusted*: food, Canada. <https://doi.org/10.25318/1810000401-eng>
9. Bank of Canada (n.d.). *Valet API*: exchange rates FXUSDCAD and FXEURCAD, target for the overnight rate V39079. <https://www.bankofcanada.ca/valet/docs>
10. Federal Reserve Bank of St. Louis (n.d.). *FRED*: crude oil price, series DCOILWTICO, and unemployment rate of Canada, series [LRUNTTTTCAM156S](https://fred.stlouisfed.org/series/LRUNTTTTCAM156S). <https://fred.stlouisfed.org/series/DCOILWTICO>
11. Sun, Y., Wang, Y., Jin, Y., Chan, D., and Koehler, J. (2017). *Geo-level Bayesian hierarchical media mix modeling*. Google. <https://research.google/pubs/geo-level-bayesian-hierarchical-media-mix-modeling/>
12. Jin, Y., Wang, Y., Sun, Y., Chan, D., and Koehler, J. (2017). *Bayesian methods for media mix modeling with carryover and shape effects*. Google. <https://storage.googleapis.com/gweb-research2023-media/pubtools/3806.pdf>
13. PyMC Labs (n.d.). *PyMC-Marketing documentation: Media mix modeling (MMM) in Python, end-to-end example*. <https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_example.html>
14. Google (n.d.). *Meridian documentation: Default prior distributions*. <https://developers.google.com/meridian/docs/advanced-modeling/default-prior-distributions>
15. Meta (n.d.). *Robyn documentation: Key features*. <https://facebookexperimental.github.io/Robyn/docs/features/>
16. Google (n.d.). *Meridian documentation: Set the max_lag parameter*. <https://developers.google.com/meridian/docs/advanced-modeling/set-max-lag-parameter>
17. PyMC Labs (n.d.). *PyMC-Marketing documentation: GeometricAdstock*. <https://www.pymc-marketing.io/en/stable/api/generated/pymc_marketing.mmm.components.adstock.GeometricAdstock.html>
18. PyMC Labs (n.d.). *PyMC-Marketing documentation: MMM end-to-end case study*. <https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_case_study.html>
19. Google (n.d.). *Meridian documentation: Set knots*. <https://developers.google.com/meridian/docs/advanced-modeling/setting-knots>
20. Google (n.d.). *Meridian documentation: Control variables*. <https://developers.google.com/meridian/docs/advanced-modeling/control-variables>
21. Recast (n.d.). *Average vs marginal ROI in MMM: when to use each (and why both matter for your budget)*. <https://getrecast.com/average-vs-marginal-roi-in-mmm-when-to-use-each-and-why-both-matter-for-your-budget/>
22. Google (n.d.). *Meridian documentation: Budget optimization scenarios*. <https://developers.google.com/meridian/docs/user-guide/budget-optimization-scenarios>
23. Meta (n.d.). *Robyn: robyn_allocator, budget allocator*. <https://rdrr.io/cran/Robyn/man/robyn_allocator.html>
24. PyMC Labs (n.d.). *PyMC-Marketing documentation: Budget allocation with PyMC-Marketing*. <https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_budget_allocation_example.html>
25. Chan, D., and Perry, M. (2017). *Challenges and opportunities in media mix modeling*. Google. <https://storage.googleapis.com/gweb-research2023-media/pubtools/3803.pdf>

Documentation pages and data services carry no publication date (n.d.); they were read in December 2026.
