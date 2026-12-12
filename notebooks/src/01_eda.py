# %% [markdown]
# ### Data, target and time series
# * Company: NorthPlate, a fictional Canadian meal-kit delivery company. The data are simulated, sized from public reports of Canadian companies (data/business_economics.json), with real weather, holidays, food prices and economic series as outside drivers.
# * Purpose of this notebook: decide what the model is fitted on, and learn what the data can and cannot say.
#
# #### Goal in numbers
# * Target: a candidate that carries money (orders or sales), chosen by how much of its leftover variation (after trend and season) total spend explains; within 5 points the simpler one is taken. Visits and new customers are shown for comparison.
# * Inputs: spend series with pairwise correlation below 0.8 and variance inflation factor below 5.
# * Controls: kept when related to the leftover of the target (p below 0.05), not collinear with the trend or with each other (correlation below 0.8, variance inflation factor below 5), then chosen by the stepwise rule of example_stepwise.ipynb.
# * Stationarity: the remainder of the target after trend and season must pass ADF (p below 0.05) and KPSS (p above 0.05).

# %%
import os
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.outliers_influence import variance_inflation_factor

# %%
# paths and fixed names
warnings.filterwarnings('ignore')
ROOTPATH = os.path.dirname(os.getcwd())
DATAPATH = os.path.join(ROOTPATH, 'data')
RESULTSPATH = os.path.join(ROOTPATH, 'results')
channels = ['search', 'social', 'video', 'influencer', 'blogs']
regions = ['Ontario', 'Quebec', 'British Columbia', 'Prairies and Atlantic']
spendcols = ['spend_' + c for c in channels]
ntest = 26
results = {}

# %% [markdown]
# ### Load the weekly table
# * One row per week and region. The last 26 weeks are the test and are not used for any decision in this notebook.

# %%
# load, add total spend, split in time
table = pd.read_csv(os.path.join(DATAPATH, 'generated', 'weekly_panel.csv'), parse_dates=['week'])
table['spend_total'] = table[spendcols].sum(axis=1)
weeks = np.sort(table['week'].unique())
cut = weeks[len(weeks) - ntest]
build = table[table['week'] < cut].reset_index(drop=True)
test = table[table['week'] >= cut].reset_index(drop=True)
print('window ' + str(weeks[0])[:10] + ' to ' + str(weeks[-1])[:10] + ', weeks ' + str(len(weeks)) + ', regions ' + str(table['region'].nunique()))
print('building part: x ' + str(build[spendcols].shape) + ', y ' + str(build['orders'].shape) + ', until ' + str(build['week'].max())[:10])
print('test part: x ' + str(test[spendcols].shape) + ', y ' + str(test['orders'].shape) + ', from ' + str(test['week'].min())[:10])
print('missing values ' + str(int(table.isna().sum().sum())) + ', columns ' + str(table.shape[1]))
print('features: weekly spend by channel in dollars: ' + ', '.join(spendcols))
print('example row x: ' + str(build[spendcols].iloc[0].to_dict()))
print('example row y: orders ' + str(int(build['orders'].iloc[0])) + ', region ' + build['region'].iloc[0])

# %% [markdown]
# ### First numbers
# * Total spend and outcome, spend per week by channel, and the split as it is today (the last 52 weeks of the building part).

# %%
# first sums over the building part and the business frame from public reports
with open(os.path.join(DATAPATH, 'business_economics.json')) as handle:
    economics = json.load(handle)
margin = economics['cost_structure_share_of_net_sales']['gross_margin']
lastyear = build[build['week'] >= build['week'].max() - pd.Timedelta(weeks=51)]
print('building part: spend ' + str(int(build['spend_total'].sum())) + ' dollars, orders ' + str(int(build['orders'].sum())) + ', sales ' + str(int(build['sales'].sum())) + ' dollars')
print('sales per dollar of spend, all sources: ' + str(round(build['sales'].sum() / build['spend_total'].sum(), 1)) + ' (not a return on spend: most orders come without ads)')
print('last 52 weeks: spend ' + str(int(lastyear['spend_total'].sum())) + ', sales ' + str(int(lastyear['sales'].sum())) + ', spend as a share of sales ' + str(round(100 * lastyear['spend_total'].sum() / lastyear['sales'].sum(), 1)) + ' percent')
print('average order value ' + str(round(lastyear['sales'].sum() / lastyear['orders'].sum(), 1)) + ' dollars, gross margin ' + str(margin) + ', value of one more order ' + str(round(margin * lastyear['sales'].sum() / lastyear['orders'].sum(), 1)) + ' dollars, break-even sales per ad dollar ' + str(round(1 / margin, 2)))
national = build.groupby('week')[spendcols].sum()
summary = pd.DataFrame({'mean per week': national.mean(), 'median per week': national.median(), 'largest week': national.max(), 'share of weeks with spend': (build[spendcols] > 0).mean(), 'share of spend last 52 weeks': lastyear[spendcols].sum() / lastyear['spend_total'].sum()})
print(summary.round(2).to_string())
results['first numbers'] = {'spend': float(build['spend_total'].sum()), 'orders': float(build['orders'].sum()), 'sales': float(build['sales'].sum()), 'spend share of sales last 52 weeks': float(lastyear['spend_total'].sum() / lastyear['sales'].sum()), 'order value last 52 weeks': float(lastyear['sales'].sum() / lastyear['orders'].sum())}

# %% [markdown]
# #### Reading
# * Spend is 2.28 million dollars over the building part, with 447,148 orders and 44.3 million dollars of sales. Sales per dollar of spend over all sources are 19.5. This is not a return on spend: the gap to the return the model finds is the baseline.
# * In the last 52 weeks spend is 4.8 percent of sales, just under the 5 to 10 percent that BDC names for consumer businesses.
# * An order is worth 103.1 dollars of sales and 43.3 dollars of margin before marketing. Ads pay when they bring more than 2.38 dollars of sales per dollar.
# * Search and social are always on (100 and 97 percent of the region-weeks). Video, influencers and blogs are bought in bursts (35, 18 and 24 percent). Bursts are the variation the model learns from.
# * Two questions for the model: is this split the most profitable one, and does every channel bring back more than it costs?

# %% [markdown]
# ### How the budget is set today
# * The company follows traditional rules: the total is a fixed share of sales (percentage-of-sales method), every region gets a budget in proportion to its sales, and the split by channel follows the orders that the ad platforms report on the last click.
# * Check both against the data.

# %%
# budget by region against sales by region, and the last-click report by channel, last 52 weeks of the building part
byregion = lastyear.groupby('region')[['sales', 'spend_total', 'orders']].sum().loc[regions]
population = lastyear.groupby('region')['population'].first().loc[regions]
shares = pd.DataFrame({'share of sales': byregion['sales'] / byregion['sales'].sum(), 'share of spend': byregion['spend_total'] / byregion['spend_total'].sum(), 'spend per 1000 people and week': byregion['spend_total'] / 52 / (population / 1000), 'orders per 1000 people and week': byregion['orders'] / 52 / (population / 1000)})
print(shares.round(3).to_string())
clickcols = ['lastclick_orders_' + c for c in channels]
report = pd.DataFrame({'spend': lastyear[spendcols].sum().to_numpy(), 'last-click orders': lastyear[clickcols].sum().to_numpy()}, index=channels)
report['share of spend'] = report['spend'] / report['spend'].sum()
report['share of last-click orders'] = report['last-click orders'] / report['last-click orders'].sum()
report['spend per last-click order'] = report['spend'] / report['last-click orders']
print(report.round(2).to_string())
print('last-click orders as a share of all orders: ' + str(round(float(report['last-click orders'].sum() / lastyear['orders'].sum()), 3)))
results['budget today'] = {'by region': shares.to_dict(), 'last click': report.to_dict()}

# %% [markdown]
# #### Reading
# * The regional rule shows in the data: the share of spend follows the share of sales within 3 points in every region (Ontario 37.8 against 40.2 percent, Quebec 26.0 against 25.3).
# * The consequence: regions that order more per head are bought more heavily (Quebec 0.316 and British Columbia 0.308 dollars per 1000 people and week, Prairies and Atlantic 0.217).
# * The channel split follows the last-click report. Search and social get 72 percent of the spend and 82 percent of the reported orders. Blogs, whose coupon links are counted at the checkout, look as cheap as search and social (15.18 dollars per reported order against 13.28 and 17.61). Video looks five times dearer (69.57) and gets little.
# * Last-click cannot see which orders would have come anyway. Whether the report is right is what the model has to answer.
# * Last-click orders are 29.2 percent of all orders.

# %%
# function: trend and yearly cycle columns for a list of weeks
def time_basis(dates, order):
    position = np.arange(len(dates)) / len(dates)
    day = pd.to_datetime(pd.Series(dates)).dt.dayofyear.to_numpy().astype(float)
    cols = [np.ones(len(dates)), position, position ** 2]
    for k in range(1, order + 1):
        cols.append(np.sin(2.0 * np.pi * k * day / 365.25))
        cols.append(np.cos(2.0 * np.pi * k * day / 365.25))
    return np.column_stack(cols)

# %%
# function: what a least-squares fit on a basis leaves unexplained
def leftover(values, basis):
    return values - basis.dot(np.linalg.lstsq(basis, values, rcond=None)[0])

# %%
# function: share of the leftover variation of a target (after trend and season, by region) that total spend of the week and of the two weeks before explains
def explained_by_spend(frame, target):
    rows = []
    for region in regions:
        part = frame[frame['region'] == region].sort_values('week')
        basis = time_basis(part['week'].to_numpy(), 2)
        y = leftover(np.log(part[target].to_numpy(dtype=float)), basis)
        spend = np.log1p(part['spend_total'].to_numpy())
        lags = np.column_stack([leftover(np.roll(spend, lag), basis) for lag in range(3)])[2:]
        fit = sm.OLS(y[2:], sm.add_constant(lags)).fit()
        rows.append(fit.rsquared)
    return float(np.mean(rows))

# %% [markdown]
# ### Which target
# * Candidates: orders, sales, average order value, visits, first orders of new customers.
# * Question for each: after trend and season are taken out, how much of what is left does total spend explain?

# %%
# compare the candidate targets
build['order_value'] = build['sales'] / build['orders']
candidates = ['orders', 'sales', 'order_value', 'sessions', 'new_customers']
targetshare = {name: explained_by_spend(build, name) for name in candidates}
for name in candidates:
    print(name + ': spend explains ' + str(round(100 * targetshare[name], 1)) + ' percent of the leftover variation')
results['target choice'] = targetshare

# %% [markdown]
# #### Reading
# * Visits (65.0 percent) and first orders of new customers (60.3) follow spend most closely, but neither is money: visits are a step on the way to an order, and new customers leave out repeat orders.
# * Of the two candidates that carry money, sales (48.6) and orders (45.5) are close, 3.1 points apart. The order value is hardly moved by spend (4.3 percent): ads bring more orders, not larger ones.
# * Target: weekly orders. By the rule of the goal the simpler of two close candidates is taken; sales follow as orders times the order value.

# %%
# orders over time by region, the test weeks in another colour
fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
for i, region in enumerate(regions):
    part = table[table['region'] == region]
    ax[i].plot(part['week'][part['week'] < cut], part['orders'][part['week'] < cut], color='tab:blue', linewidth=1, label='building part')
    ax[i].plot(part['week'][part['week'] >= cut], part['orders'][part['week'] >= cut], color='tab:orange', linewidth=1, label='test')
    ax[i].set_ylabel(region, fontsize=8)
ax[0].legend(fontsize=8, ncol=2)
ax[0].set_title('Weekly orders by region')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Spend by channel, next to the outcome
# * National weekly spend of every channel next to national weekly orders, with the correlation in the title.
# * A correlation shows co-movement, not what a dollar buys: orders are a sum over all channels and the baseline.

# %%
# weekly spend per channel and its correlation with orders, same week and with the three weeks before
nationalall = build.groupby('week')[spendcols + ['orders']].sum()
corrrows = {}
fig, ax = plt.subplots(len(channels), 2, figsize=(11, 1.8 * len(channels)), sharex=True)
for i, c in enumerate(channels):
    same = float(np.corrcoef(nationalall['spend_' + c], nationalall['orders'])[0, 1])
    rolled = nationalall['spend_' + c].rolling(4, min_periods=1).sum()
    four = float(np.corrcoef(rolled, nationalall['orders'])[0, 1])
    corrrows[c] = {'same week': same, 'week and three before': four}
    ax[i, 0].plot(nationalall.index, nationalall['spend_' + c], color='tab:blue', linewidth=1)
    ax[i, 0].set_title(c + ': weekly spend', fontsize=9)
    ax[i, 1].plot(nationalall.index, nationalall['orders'], color='tab:orange', linewidth=1)
    ax[i, 1].set_title('orders, r = ' + str(round(same, 2)) + ' with ' + c + ' spend', fontsize=9)
plt.tight_layout()
print(pd.DataFrame(corrrows).T.round(2).to_string())
plt.show()
results['spend and orders correlation'] = corrrows

# %% [markdown]
# #### Reading
# * No channel stands out: search 0.33, blogs 0.32, influencers 0.28, social 0.27, video 0.10 in the same week. Blogs move more closely with orders over four weeks (0.39), a first sign of a delayed response.
# * Search is bought by the click, so its spend is expected to rise when more people look for meal kits. Part of its correlation with orders may be demand, not effect: search interest goes into the model as a control.

# %% [markdown]
# ### Regional campaigns
# * The model learns from differences between regions: the same channel is bought in different weeks and at different strength per head.

# %%
# spend per 1000 people by region for every channel, and how strongly the regions move together
perhead = build.copy()
for c in channels:
    perhead['head_' + c] = perhead['spend_' + c] / (perhead['population'] / 1000)
fig, ax = plt.subplots(len(channels), 1, figsize=(11, 1.7 * len(channels)), sharex=True)
shades = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
between = {}
for i, c in enumerate(channels):
    pivot = perhead.pivot(index='week', columns='region', values='head_' + c)[regions]
    for k, region in enumerate(regions):
        ax[i].plot(pivot.index, pivot[region], color=shades[k], linewidth=0.8, label=region)
    corr = pivot.corr().to_numpy()
    between[c] = float(corr[np.triu_indices(4, 1)].mean())
    ax[i].set_ylabel(c, fontsize=8)
ax[0].legend(fontsize=7, ncol=4)
ax[0].set_title('Weekly spend per 1000 people by region')
plt.tight_layout()
for c in channels:
    print(c + ': mean correlation of spend between regions ' + str(round(between[c], 2)))
plt.show()
results['spend correlation between regions'] = between

# %% [markdown]
# #### Reading
# * Every channel is bought at different times and strengths in different regions: the mean correlation of spend per head between regions is at most 0.08 (search 0.06, social 0.06, video 0.01, influencers 0.02, blogs 0.08).
# * This is what a model with regions can use: the same channel high in one region and low in another in the same week.

# %% [markdown]
# ### Media factors and the leak check
# * The table also holds impressions, clicks and the number of creatives per channel.
# * Clicks and impressions are steps on the way from spend to an order. The check: how closely do they follow the orders that the platforms report for the same channel?
# * The price of exposure moves with the season, so a dollar buys fewer impressions before Christmas.

# %%
# correlation of spend, impressions and clicks with the last-click orders of the same channel, and the price per 1000 impressions by quarter
leakrows = {}
for c in channels:
    leakrows[c] = {'spend': float(np.corrcoef(build['spend_' + c], build['lastclick_orders_' + c])[0, 1]), 'impressions': float(np.corrcoef(build['impressions_' + c], build['lastclick_orders_' + c])[0, 1]), 'clicks': float(np.corrcoef(build['clicks_' + c], build['lastclick_orders_' + c])[0, 1])}
print(pd.DataFrame(leakrows).T.round(3).to_string())
quarter = build['week'].dt.quarter
pricerows = {}
for c in channels:
    pricerows[c] = (1000 * build.groupby(quarter)['spend_' + c].sum() / build.groupby(quarter)['impressions_' + c].sum()).to_dict()
print('price per 1000 impressions by quarter')
print(pd.DataFrame(pricerows).T.round(2).to_string())
results['leak check'] = leakrows
results['price of exposure by quarter'] = pricerows

# %% [markdown]
# #### Reading
# * Impressions and clicks follow the reported orders as closely as spend does (social 0.918 and 0.910 against 0.912). They are steps on the way from spend to an order, add nothing as inputs and stay out of the model. They remain media facts for reporting.
# * The price of 1000 impressions rises in the fourth quarter for social (12.59 against 10.92 to 11.01) and video (10.02 against 8.76 to 9.01). Spend at a constant price of exposure is tested as an alternative input in the experiments notebook.

# %%
# function: variance inflation factor of every column of a table
def vif_table(frame):
    values = sm.add_constant(frame.to_numpy(dtype=float))
    return pd.Series([variance_inflation_factor(values, k + 1) for k in range(frame.shape[1])], index=frame.columns)

# %% [markdown]
# ### Collinearity of the spend series
# * Pairwise correlations of weekly spend, and the variance inflation factor of every channel given the others and a time trend, on the rows of all regions.

# %%
# correlations and variance inflation factors of spend
spendcorr = build[spendcols].corr()
print(spendcorr.round(2).to_string())
withtrend = build[spendcols].copy()
withtrend['trend'] = build['week'].rank(method='dense')
vifspend = vif_table(withtrend)
print('variance inflation factors')
print(vifspend.round(2).to_string())
largest = float(np.abs(spendcorr.to_numpy()[np.triu_indices(len(channels), 1)]).max())
print('largest pairwise correlation ' + str(round(largest, 2)) + ', largest factor ' + str(round(float(vifspend[spendcols].max()), 2)))
results['spend collinearity'] = {'largest correlation': largest, 'largest factor': float(vifspend[spendcols].max())}

# %% [markdown]
# #### Reading
# * Largest pairwise correlation 0.33 (search and social), largest variance inflation factor 1.23: nothing forces channels together.
# * This is necessary, not sufficient. Whether the model can tell the channels apart is checked with the sampler in the experiments notebook.

# %% [markdown]
# ### Trend, season and stationarity
# * Decompose the log of weekly orders of every region into trend, season and remainder.
# * Test the target and the remainder with ADF (null: not stationary) and KPSS (null: stationary).

# %%
# function: strength of trend and season of one series from its decomposition, and the stationarity tests of the series and of its remainder
def decompose_region(values):
    parts = STL(values, period=52, robust=True).fit()
    trendstrength = max(0.0, 1.0 - parts.resid.var() / (parts.resid + parts.trend).var())
    seasonstrength = max(0.0, 1.0 - parts.resid.var() / (parts.resid + parts.seasonal).var())
    row = {'trend strength': trendstrength, 'season strength': seasonstrength}
    row['ADF p, orders'] = adfuller(values)[1]
    row['KPSS p, orders'] = kpss(values, regression='c', nlags='auto')[1]
    row['ADF p, remainder'] = adfuller(parts.resid)[1]
    row['KPSS p, remainder'] = kpss(parts.resid, regression='c', nlags='auto')[1]
    return row, parts

# %%
# decomposition and tests by region
decomposition = {}
fig, ax = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True)
for k, region in enumerate(regions):
    part = build[build['region'] == region].sort_values('week')
    row, parts = decompose_region(np.log(part['orders'].to_numpy(dtype=float)))
    decomposition[region] = row
    ax[0].plot(part['week'], parts.trend, color=shades[k], linewidth=1, label=region)
    ax[1].plot(part['week'], parts.seasonal, color=shades[k], linewidth=0.8)
    ax[2].plot(part['week'], parts.resid, color=shades[k], linewidth=0.6)
ax[0].set_title('Trend, season and remainder of log orders')
ax[0].legend(fontsize=7, ncol=4)
ax[0].set_ylabel('trend', fontsize=8)
ax[1].set_ylabel('season', fontsize=8)
ax[2].set_ylabel('remainder', fontsize=8)
plt.tight_layout()
print(pd.DataFrame(decomposition).T.round(3).to_string())
plt.show()
results['decomposition'] = decomposition

# %%
# number of yearly Fourier pairs by AIC, and how far the yearly pattern of spend follows that of orders
aicrows = {}
for order in range(0, 6):
    total = 0.0
    for region in regions:
        part = build[build['region'] == region].sort_values('week')
        total = total + sm.OLS(np.log(part['orders'].to_numpy(dtype=float)), time_basis(part['week'].to_numpy(), order)).fit().aic
    aicrows[order] = total
for order in aicrows:
    print('Fourier pairs ' + str(order) + ': AIC ' + str(round(aicrows[order], 1)))
weekofyear = build['week'].dt.isocalendar().week.astype(int)
seasonorders = np.log(build['orders']).groupby(weekofyear).mean()
seasonspend = np.log1p(build['spend_total']).groupby(weekofyear).mean()
seasoncorr = float(np.corrcoef(seasonorders, seasonspend)[0, 1])
print('correlation of the yearly pattern of spend with that of orders: ' + str(round(seasoncorr, 2)))
results['fourier aic'] = aicrows
results['season of spend against orders'] = seasoncorr

# %% [markdown]
# #### Reading
# * Season is clear in every region (strength 0.47 to 0.58). The trend is moderate in Prairies and Atlantic (0.30) and weak elsewhere (at most 0.09).
# * Orders: ADF rejects a unit root in every region (p 0.0). KPSS rejects a fixed level only in Prairies and Atlantic (p 0.010; the others 0.088 to 0.100), the region that grows.
# * The remainder passes both tests in all regions (ADF p at most 0.015, KPSS p 0.1, the upper end of the test's table): the goal is met.
# * AIC falls from 2 Fourier pairs (-1114.1) to 4 (-1140.3). The model starts with 2, the published default, and the experiments test 4.
# * The yearly pattern of spend follows that of orders (0.66): money is spent when demand is high. Season and a measure of demand have to be controlled, or the channels get credit for the season.

# %% [markdown]
# ### Carry-over and diminishing returns, a first look
# * Carry-over: regress the leftover of log orders on total spend of the same week and of the weeks before.
# * Diminishing returns: per channel, does a squared term of spend per head improve a regression of the leftover (AIC), and is its sign negative?
# * Both are rough: the model estimates its own carry-over and curves.

# %%
# lag profile of total spend and the curvature check per channel, pooled over regions after trend and season are removed by region
lagparts = []
leftparts = []
curveparts = {c: [] for c in channels}
for region in regions:
    part = build[build['region'] == region].sort_values('week')
    basis = time_basis(part['week'].to_numpy(), 2)
    leftparts.append(leftover(np.log(part['orders'].to_numpy(dtype=float)), basis)[4:])
    head = part['spend_total'].to_numpy() / (part['population'].iloc[0] / 1000)
    lagparts.append(np.column_stack([leftover(np.roll(head, lag), basis) for lag in range(5)])[4:])
    for c in channels:
        one = part['spend_' + c].to_numpy() / (part['population'].iloc[0] / 1000)
        curveparts[c].append(np.column_stack([leftover(one, basis), leftover(one ** 2, basis)])[4:])
left = np.concatenate(leftparts)
lagfit = sm.OLS(left, sm.add_constant(np.concatenate(lagparts))).fit()
lagshare = np.maximum(lagfit.params[1:], 0) / np.maximum(lagfit.params[1:], 0).sum()
print('share of the response by week after the spend: ' + ', '.join([str(round(100 * v)) + ' percent' for v in lagshare]))
curverows = {}
for c in channels:
    x = np.concatenate(curveparts[c])
    straight = sm.OLS(left, sm.add_constant(x[:, :1])).fit()
    curved = sm.OLS(left, sm.add_constant(x)).fit()
    curverows[c] = {'AIC straight': straight.aic, 'AIC curved': curved.aic, 't of the squared term': float(curved.tvalues[2])}
print(pd.DataFrame(curverows).T.round(2).to_string())
results['lag profile'] = [float(v) for v in lagshare]
results['curvature'] = curverows

# %% [markdown]
# #### Reading
# * First look at carry-over: 63 percent of the response in the week of the spend and 22 percent in the week after; the later weeks are small and uneven (2, 7 and 6 percent).
# * The rough check finds no clear bend for any channel (the strongest hint is social, t -1.43). The shape of the curves is left to the model and its priors.

# %% [markdown]
# ### Controls: candidates from outside and inside the company
# * Calendar: statutory holidays by province, school breaks.
# * Weather (Open-Meteo, real): temperature, its departure from the usual value of the season, rain, snow.
# * Prices and economy (real): food price index (Statistics Canada), exchange rate and policy rate (Bank of Canada), oil price and unemployment (FRED).
# * Outside events (real dates, approximate): severe weather, wildfire smoke, the grocery boycott of May 2024, the sales tax holiday of winter 2024 to 2025.
# * Company and market: own promotion discount, own price index, competitor promotion index from an ad-intelligence tool, search interest in meal kits.
# * New features built here: the own price against food prices in general, and the logs of the index series.

# %%
# candidate controls with engineered features
build['relative_price'] = np.log(build['price_index'] / build['food_cpi'])
build['log_search_index'] = np.log(build['category_search_index'])
build['log_food_cpi'] = np.log(build['food_cpi'])
build['log_oil'] = np.log(build['oil_cad'])
controls = ['promo_discount', 'relative_price', 'price_index', 'competitor_promo_index', 'log_search_index', 'holiday_days', 'school_break', 'temperature', 'temperature_anomaly', 'precipitation', 'precipitation_anomaly', 'snowfall', 'log_food_cpi', 'usd_cad', 'log_oil', 'policy_rate', 'unemployment_rate', 'event_severe_weather', 'event_wildfire_smoke', 'event_grocery_boycott', 'event_sales_tax_holiday']
print('candidate controls: ' + str(len(controls)))
print(build[controls].describe().T[['mean', 'std', 'min', 'max']].round(3).to_string())

# %%
# function: leftover of log orders after trend, season and spend per head of every channel (same week and the week before), and the candidate controls centred within the region, stacked over regions
def leftover_table(frame, names):
    parts = []
    for region in regions:
        part = frame[frame['region'] == region].sort_values('week')
        basis = time_basis(part['week'].to_numpy(), 2)
        head = part[spendcols].to_numpy() / (part['population'].iloc[0] / 1000)
        full = np.column_stack([basis, np.log1p(head), np.log1p(np.roll(head, 1, axis=0))])
        out = pd.DataFrame({'leftover': leftover(np.log(part['orders'].to_numpy(dtype=float)), full)[1:]})
        position = np.arange(len(part))[1:] / len(part)
        out['trend'] = position - position.mean()
        for name in names:
            out[name] = (part[name].to_numpy(dtype=float) - part[name].mean())[1:]
        parts.append(out)
    return pd.concat(parts, ignore_index=True)

# %% [markdown]
# ### Controls: signal and collinearity
# * Signal: a one-feature regression of the leftover on each candidate (p-value).
# * Collinearity: correlation with the time trend and with the other candidates, variance inflation factor.
# * Rule: from every pair with a correlation above 0.8 keep the one with the stronger relation to the leftover; drop candidates with a correlation above 0.8 with the trend.

# %%
# signal of every candidate and its correlation with the trend
screen = leftover_table(build, controls)
signal = {}
for name in controls:
    fit = sm.OLS(screen['leftover'], sm.add_constant(screen[[name]])).fit()
    signal[name] = {'correlation with leftover': float(np.corrcoef(screen[name], screen['leftover'])[0, 1]), 'p value': float(fit.pvalues[name]), 'correlation with trend': float(np.corrcoef(screen[name], screen['trend'])[0, 1])}
signaltable = pd.DataFrame(signal).T
signaltable['factor'] = vif_table(screen[controls + ['trend']])[controls]
print(signaltable.round(3).to_string())
results['control screen'] = signaltable.to_dict()

# %%
# apply the collinearity rule: drop what follows the trend, then one of every highly correlated pair
kept = [name for name in controls if abs(signal[name]['correlation with trend']) <= 0.8]
droppedtrend = [name for name in controls if name not in kept]
pairs = screen[kept].corr().abs()
droppedpair = []
for a in list(kept):
    for b in list(kept):
        if a < b and a in kept and b in kept and pairs.loc[a, b] > 0.8:
            weaker = a if abs(signal[a]['correlation with leftover']) < abs(signal[b]['correlation with leftover']) else b
            kept.remove(weaker)
            droppedpair.append(weaker + ' (pair with ' + (b if weaker == a else a) + ', r = ' + str(round(float(pairs.loc[a, b]), 2)) + ')')
print('dropped, follows the trend: ' + ', '.join(droppedtrend))
print('dropped, one of a collinear pair: ' + ', '.join(droppedpair))
print('left after the collinearity rule: ' + ', '.join(kept))
print('largest variance inflation factor among them: ' + str(round(float(vif_table(screen[kept + ['trend']])[kept].max()), 2)))
results['controls dropped for trend'] = droppedtrend
results['controls dropped for pairs'] = droppedpair

# %%
# function: hybrid stepwise selection as in example_stepwise.ipynb: add candidates in the order of their absolute correlation with the target, after each addition drop every included candidate that is no longer significant
def hybrid_stepwise(frame, target, ordered, level):
    included = []
    for name in ordered:
        included.append(name)
        fit = sm.OLS(frame[target], sm.add_constant(frame[included])).fit()
        weak = [c for c in included if fit.pvalues[c] > level]
        while len(weak) > 0:
            worst = max(weak, key=lambda c: fit.pvalues[c])
            included.remove(worst)
            print('step ' + name + ': removed ' + worst + ', p = ' + str(round(float(fit.pvalues[worst]), 3)))
            if len(included) == 0:
                break
            fit = sm.OLS(frame[target], sm.add_constant(frame[included])).fit()
            weak = [c for c in included if fit.pvalues[c] > level]
    return included, sm.OLS(frame[target], sm.add_constant(frame[included])).fit()

# %% [markdown]
# ### Controls: stepwise selection
# * The stepwise rule of example_stepwise.ipynb, on the candidates that passed the collinearity rule, with a significance level of 0.05.
# * The selected controls go to the model notebook, where each is tested again as a block on the time folds.

# %%
# run the stepwise selection
ordered = sorted(kept, key=lambda name: abs(signal[name]['correlation with leftover']), reverse=True)
selected, stepfit = hybrid_stepwise(screen, 'leftover', ordered, 0.05)
print('selected controls: ' + ', '.join(selected))
print('share of the leftover variation they explain: ' + str(round(100 * stepfit.rsquared, 1)) + ' percent')
print(pd.DataFrame({'coefficient': stepfit.params, 'p value': stepfit.pvalues}).round(4).to_string())
results['controls selected'] = selected
results['controls not selected'] = [name for name in kept if name not in selected]
results['stepwise r squared'] = float(stepfit.rsquared)

# %% [markdown]
# #### Reading
# * 21 candidates. Three follow the trend (price index 0.946, food price index 0.973, unemployment 0.921) and are dropped; the own price stays in as the price against food prices in general. Rain is kept as its departure from the season (pair correlation 0.89).
# * The stepwise rule keeps nine: promotion discount, rain anomaly, competitor promotions, search interest, temperature anomaly, holidays, school breaks, the exchange rate and temperature. Together they explain 44.6 percent of the leftover.
# * Not selected: the relative price (it left when the exchange rate entered, p 0.064), the sales tax holiday, snowfall, the grocery boycott, severe weather, wildfire smoke, policy rate and oil.
# * The exchange rate has no obvious mechanism for a meal-kit company and is related to the trend (0.61); its p-value is 0.044. The experiments notebook tests every selected control on the time folds.
# * The search interest index measures demand that the own ads do not drive. It is the control against spend that follows demand.

# %% [markdown]
# ### Scaling across regions
# * Regions differ in size by a factor of about three. Spend and orders per 1000 people put them on one footing, so that one saturation curve per channel can be shared.

# %%
# spend and orders per 1000 people by region, building part
sizes = build.groupby('region').agg(population=('population', 'first'), orders=('orders', 'mean'), spend=('spend_total', 'mean')).loc[regions]
sizes['orders per 1000 people'] = sizes['orders'] / (sizes['population'] / 1000)
sizes['spend per 1000 people'] = sizes['spend'] / (sizes['population'] / 1000)
print(sizes.round(3).to_string())
results['sizes'] = sizes.to_dict()

# %% [markdown]
# #### Reading
# * Orders per 1000 people: 0.039 in Prairies and Atlantic against 0.055 to 0.065 elsewhere. Spend per 1000 people: 0.223 against 0.270 to 0.316.
# * The model works with spend per 1000 people and shares the scale of every channel across regions. Every region gets its own baseline.

# %%
# save the modelling table with the engineered features for all weeks, and the results of this notebook
table['relative_price'] = np.log(table['price_index'] / table['food_cpi'])
table['log_search_index'] = np.log(table['category_search_index'])
os.makedirs(os.path.join(DATAPATH, 'model'), exist_ok=True)
table.to_csv(os.path.join(DATAPATH, 'model', 'model_table.csv'), index=False)
results['split'] = {'weeks': int(len(weeks)), 'test weeks': ntest, 'first test week': str(cut)[:10]}
with open(os.path.join(RESULTSPATH, '01_eda.json'), 'w') as handle:
    json.dump(results, handle, indent=1, default=float)
print('saved the modelling table ' + str(table.shape) + ' and the results file')

# %% [markdown]
# ### Summary and triage
# * Target: weekly orders by region. Inputs: spend of five channels. Left out: impressions and clicks (steps on the way) and last-click orders (a platform report, kept for comparison).
# * Data: 204 building weeks by 4 regions, 816 rows. The last 26 weeks are the test.
# * Today's budget follows traditional rules: a share of sales by region, and a channel split that follows the last-click report.
# * Search is always on (spend in every region-week) and is expected to follow demand. Its average effect will be the least certain number. A candidate for an experiment.
# * Spend follows the season (0.66): season and search interest are controlled.
# * Regional campaigns give independent variation for every channel.
# * Carried to the experiments notebook: 2 Fourier pairs to start (4 to test), a carry-over window of 8 weeks (first look: two weeks), nine candidate controls to test on the folds, spend per 1000 people with shared scales, spend at a constant price of exposure as an alternative input.
# * The data are simulated: methods transfer, exact numbers do not.
