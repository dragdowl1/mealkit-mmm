# %% [markdown]
# ### Results and budget
# * Company: NorthPlate, a fictional Canadian meal-kit delivery company (simulated data).
# * This notebook turns the saved draws of the production fit into business numbers, checks them against the answer key of the simulator, and compares budget plans.
# * Period for every business number: the plan year, the last 52 weeks of the data.
#
# #### Goal in numbers
# * Truth: at least 80 percent of the true values of orders added by region and channel lie inside the 90 percent ranges of the model.
# * Budget rule that counts: equal marginal return with every region-channel budget inside 30 percent of today's (the convention of Meridian). A plan is recommended only when it earns more profit than today's plan in at least 95 percent of the draws.
# * Levels: certain (95 percent of the draws are at least this good), expected (median), best case (10 percent of the draws are better).

# %%
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %%
# paths, the project modules, the saved fit and the business frame
warnings.filterwarnings('ignore')
ROOTPATH = os.path.dirname(os.getcwd())
DATAPATH = os.path.join(ROOTPATH, 'data')
RESULTSPATH = os.path.join(ROOTPATH, 'results')
MODELPATH = os.path.join(ROOTPATH, 'models')
DOCSPATH = os.path.join(ROOTPATH, 'docs')
sys.path.insert(0, os.path.join(ROOTPATH, 'engine'))
import mmm_core as core
import mmm_geo as geo
import mealkit_mmm as mk
channels = mk.CHANNELS
regions = mk.REGIONS
LABELS = mk.LABELS
posterior, saved = mk.load_fit(MODELPATH, 'production_fit')
form = saved['form']
with open(os.path.join(DATAPATH, 'business_economics.json')) as handle:
    economics = json.load(handle)
margin = economics['cost_structure_share_of_net_sales']['gross_margin']
results = {}
print('saved fit: ' + str(saved['chains']) + ' chains of ' + str(saved['draws per chain']) + ' draws, convergence limits met: ' + str(saved['convergence']['passed']))
print('form: ' + json.dumps(form))

# %% [markdown]
# ### The plan year
# * Spend by region and channel in the last 52 weeks, the order value by region, and what one more order is worth: the order value times the gross margin of 42 percent (cost of food, packaging, kitchen labour and delivery taken off, marketing not).

# %%
# the plan year: spend, orders, order value, value of an order
table = mk.load_table(os.path.join(DATAPATH, 'model', 'model_table.csv'))
weeks = np.sort(table['week'].unique())
nweeks = len(weeks)
frame, inputnames = mk.input_table(table, form['inputs'], nweeks)
panel = mk.make_panel(frame, 'orders', inputnames, form['controls'])
design = mk.make_design(panel, nweeks, form['knots'], form['fourier'])
year = panel['spend'][nweeks - 52:]
dollars = np.stack([mk.wide(table, 'spend_' + c) for c in channels], axis=2)[nweeks - 52:]
orders = panel['target'][nweeks - 52:]
sales = mk.wide(table, 'sales')[nweeks - 52:]
ordervalue = sales.sum(axis=0) / orders.sum(axis=0)
value = margin * ordervalue
breakeven = 1.0 / margin
thin = np.arange(0, len(posterior['cost']), 4)
cost = posterior['cost'][thin]
halfspend = posterior['halfspend'][thin]
print('plan year ' + str(weeks[nweeks - 52])[:10] + ' to ' + str(weeks[-1])[:10])
print('spend ' + str(int(dollars.sum())) + ' dollars, orders ' + str(int(orders.sum())) + ', sales ' + str(int(sales.sum())) + ' dollars, spend as a share of sales ' + str(round(100 * dollars.sum() / sales.sum(), 2)) + ' percent')
print('order value by region ' + str([round(float(v), 1) for v in ordervalue]) + ', value of one more order ' + str([round(float(v), 1) for v in value]) + ', break-even sales per ad dollar ' + str(round(breakeven, 2)))
print('spend by channel ' + str({c: int(dollars[:, :, i].sum()) for i, c in enumerate(channels)}))
print('spend by region ' + str({r: int(dollars[:, g, :].sum()) for g, r in enumerate(regions)}))
print('draws used for the results: every fourth of ' + str(len(posterior['cost'])) + ', ' + str(len(thin)))
results['plan year'] = {'first week': str(weeks[nweeks - 52])[:10], 'last week': str(weeks[-1])[:10], 'spend': float(dollars.sum()), 'orders': float(orders.sum()), 'sales': float(sales.sum()), 'order value': ordervalue.tolist(), 'value of an order': value.tolist(), 'margin': margin, 'break even': breakeven, 'spend by region and channel': dollars.sum(axis=0).tolist(), 'orders by region': orders.sum(axis=0).tolist(), 'sales by region': sales.sum(axis=0).tolist()}

# %%
# function: three levels of a series of draws where higher is better, with the 95th percentile for the technical tables
def levels(values):
    q = np.percentile(values, [5, 50, 90, 95], axis=0)
    return {'certain': q[0], 'expected': q[1], 'best case': q[2], 'p95': q[3]}

# %%
# function: a table of levels for a measure with one column per channel or region
def level_table(values, names):
    out = levels(values)
    return pd.DataFrame({key: out[key] for key in ['certain', 'expected', 'best case', 'p95']}, index=names)

# %% [markdown]
# ### What every channel adds
# * Orders added in the plan year, counted by the week of the spend, per draw. Sales per ad dollar (ROAS) is orders added times the order value over spend. Profit is orders added times the value of an order, minus spend.
# * The share of draws above break-even answers whether a channel pays at all.

# %%
# orders added, sales per ad dollar and profit by channel, national, in three levels
added = mk.plan_outcome(year, cost, halfspend)
addedsales = added * ordervalue[None, :, None]
spendcell = dollars.sum(axis=0)
roaschannel = addedsales.sum(axis=1) / spendcell.sum(axis=0)[None, :]
roasregion = addedsales.sum(axis=2) / spendcell.sum(axis=1)[None, :]
roasall = addedsales.sum(axis=(1, 2)) / spendcell.sum()
profitchannel = (added * value[None, :, None]).sum(axis=1) - spendcell.sum(axis=0)[None, :]
print('orders added by channel')
print(level_table(added.sum(axis=1), channels).round(0).to_string())
print('sales per ad dollar by channel (break-even ' + str(round(breakeven, 2)) + ')')
print(level_table(roaschannel, channels).round(2).to_string())
print('share of draws above break-even: ' + ', '.join([c + ' ' + str(round(100 * float(core.chance_above(roaschannel, breakeven)[i]), 1)) + ' percent' for i, c in enumerate(channels)]))
print('profit after ad cost by channel, dollars per year')
print(level_table(profitchannel, channels).round(0).to_string())
allrow = levels(roasall)
shareads = added.sum(axis=(1, 2)) / orders.sum()
print('all channels: sales per ad dollar certain ' + str(round(float(allrow['certain']), 2)) + ', expected ' + str(round(float(allrow['expected']), 2)) + ', best case ' + str(round(float(allrow['best case']), 2)))
print('share of all orders that come from ads: expected ' + str(round(100 * float(np.median(shareads)), 1)) + ' percent, 90 percent range ' + str(round(100 * float(np.percentile(shareads, 5)), 1)) + ' to ' + str(round(100 * float(np.percentile(shareads, 95)), 1)))
results['orders added by channel'] = level_table(added.sum(axis=1), channels).to_dict()
results['roas by channel'] = level_table(roaschannel, channels).to_dict()
results['roas by region'] = level_table(roasregion, regions).to_dict()
results['roas all'] = {key: float(v) for key, v in allrow.items()}
results['profit by channel'] = level_table(profitchannel, channels).to_dict()
results['chance above break even by channel'] = [float(v) for v in core.chance_above(roaschannel, breakeven)]
results['share of orders from ads'] = {'expected': float(np.median(shareads)), 'low': float(np.percentile(shareads, 5)), 'high': float(np.percentile(shareads, 95))}

# %% [markdown]
# #### Reading
# * Influencers return the most per ad dollar: expected 7.09, certain 6.57. Social follows with 5.58 (certain 5.06), then video with 4.43 (certain 3.91). All three are above break-even in all draws.
# * Search: expected 3.39, with a wide range from 1.89 (certain) to 5.42 (best case). It is above break-even in 83.4 percent of the draws: search as a whole probably pays, not surely. Its profit runs from -54,322 to 338,432 dollars.
# * Blogs sit near break-even: expected 2.60 against 2.38, above it in 78.7 percent of the draws; expected profit 8,449 dollars a year, with a certain level of -8,955.
# * All channels together return 4.27 dollars of sales per ad dollar (certain 3.59, best case 5.15). Ads bring 20.9 percent of all orders (17.6 to 26.8).
# * These are averages over the year. Where the next dollar should go is a different question, answered below.

# %% [markdown]
# ### By region and channel
# * The same measures for each of the 20 region-channel budgets: sales per ad dollar in three levels, and a plain grade of how much the number can be trusted.
# * Grade from the width of the 90 percent range against the expected value: below 0.5 a solid number, below 1.0 a fair estimate, otherwise a hypothesis that needs a test before money follows it.

# %%
# function: grade of an estimate from the relative width of its 90 percent range
def grade(draws):
    width = float((np.percentile(draws, 95) - np.percentile(draws, 5)) / np.median(draws))
    return ('solid' if width < 0.5 else ('fair' if width < 1.0 else 'hypothesis')), width

# %%
# sales per ad dollar by region and channel with the grade
roascell = addedsales / spendcell[None, :, :]
cellrows = []
for g, region in enumerate(regions):
    for i, c in enumerate(channels):
        label, width = grade(roascell[:, g, i])
        q = levels(roascell[:, g, i])
        cellrows.append({'region': region, 'channel': c, 'spend': float(spendcell[g, i]), 'certain': float(q['certain']), 'expected': float(q['expected']), 'best case': float(q['best case']), 'p95': float(q['p95']), 'relative width': width, 'grade': label, 'above break-even': float((roascell[:, g, i] > breakeven).mean())})
celltable = pd.DataFrame(cellrows)
print(celltable.round(2).to_string(index=False))
print('grades: ' + str(celltable['grade'].value_counts().to_dict()))
gradechannel = {c: grade(roaschannel[:, i]) for i, c in enumerate(channels)}
print('national grades by channel: ' + ', '.join([c + ' ' + gradechannel[c][0] + ' (width ' + str(round(gradechannel[c][1], 2)) + ')' for c in channels]))
results['cells'] = cellrows
results['grade by channel'] = {c: {'grade': gradechannel[c][0], 'width': gradechannel[c][1]} for c in channels}

# %% [markdown]
# #### Reading
# * 13 of the 20 regional numbers are solid, 3 are fair estimates, 4 are hypotheses. All four hypotheses are search (relative width 1.14 to 1.49): the model cannot say how much search brings in total in any region.
# * Influencers are strongest in Quebec (8.28) and British Columbia (8.21), against 5.91 in Ontario and 6.12 in Prairies and Atlantic.
# * Blogs in Quebec are the weakest budget: expected 2.08, above break-even in 20 percent of the draws.
# * Social is solid and similar everywhere (5.26 to 5.91).

# %% [markdown]
# ### Check against the answer key
# * The simulator knows what every channel really added. The true orders by region and channel in the plan year (expected value, by week of spend) are compared with the 90 percent ranges of the model. This file is opened here for the first time.
# * The last-click report of the ad platforms is shown next to it.

# %%
# function: true expected orders by region and channel in the plan year when every region-channel budget is multiplied by a factor, from the true curves of the simulator
def true_outcome(multiplier):
    x = truth['exposure'][nweeks - 52:] * multiplier[None, :, :]
    slope = np.array(settings['slope'])[None, None, :]
    people = np.array(settings['population'])[None, :, None] / 1000.0
    out = (truth['half'] / truth['costlow'])[None, :, :] * x ** slope / (truth['half'][None, :, :] ** slope + x ** slope)
    return (out * truth['modifier'][nweeks - 52:] * people).sum(axis=0)

# %%
# the answer key against the model
truth = np.load(os.path.join(DATAPATH, 'truth', 'answer_key.npz'))
with open(os.path.join(DATAPATH, 'truth', 'settings.json')) as handle:
    settings = json.load(handle)
trueadded = true_outcome(np.ones((4, 5)))
tracked = truth['tracked'][nweeks - 52:].sum(axis=0)
lowcell = np.percentile(added, 5, axis=0)
highcell = np.percentile(added, 95, axis=0)
insidecell = (trueadded >= lowcell) & (trueadded <= highcell)
print('true orders inside the 90 percent range: ' + str(int(insidecell.sum())) + ' of 20 region-channel budgets')
for g, region in enumerate(regions):
    print(region + ': ' + ', '.join([c + ' model ' + str(int(np.median(added[:, g, i]))) + ' (' + str(int(lowcell[g, i])) + ' to ' + str(int(highcell[g, i])) + '), true ' + str(int(trueadded[g, i])) + (' inside' if insidecell[g, i] else ' OUTSIDE') for i, c in enumerate(channels)]))
lastclickcell = np.stack([mk.wide(table, 'lastclick_orders_' + c) for c in channels], axis=2)[nweeks - 52:].sum(axis=0)
lastclick = lastclickcell.sum(axis=0)
nationalrows = {}
for i, c in enumerate(channels):
    draws = added[:, :, i].sum(axis=1)
    trueroas = float((trueadded[:, i] * ordervalue).sum() / spendcell[:, i].sum())
    nationalrows[c] = {'model certain': float(np.percentile(draws, 5)), 'model expected': float(np.median(draws)), 'model p95': float(np.percentile(draws, 95)), 'true': float(trueadded[:, i].sum()), 'tracked in the year': float(tracked[:, i].sum()), 'last-click report': float(lastclick[i]), 'true sales per ad dollar': trueroas, 'model sales per ad dollar': float(np.median(roaschannel[:, i]))}
nationaltable = pd.DataFrame(nationalrows).T
nationaltable['true inside range'] = (nationaltable['true'] >= nationaltable['model certain']) & (nationaltable['true'] <= nationaltable['model p95'])
nationaltable['true reaches certain'] = nationaltable['true'] >= nationaltable['model certain']
print(nationaltable.round(2).to_string())
truetotal = float(trueadded.sum())
print('all channels: model expected ' + str(int(np.median(added.sum(axis=(1, 2))))) + ' (' + str(int(np.percentile(added.sum(axis=(1, 2)), 5))) + ' to ' + str(int(np.percentile(added.sum(axis=(1, 2)), 95))) + '), true ' + str(int(truetotal)) + ', last-click report ' + str(int(lastclick.sum())))
results['truth'] = {'cells inside': int(insidecell.sum()), 'inside by cell': insidecell.tolist(), 'true added': trueadded.tolist(), 'national': nationaltable.to_dict(), 'true total': truetotal, 'last click total': float(lastclick.sum())}

# %% [markdown]
# #### Reading
# * The true value lies inside the 90 percent range for 17 of 20 region-channel budgets: the goal of at least 16 is met.
# * The three misses: influencers in Quebec (true 931, range 754 to 926), video in British Columbia (true 213, at the lower end of 213 to 333) and blogs in Prairies and Atlantic (true 165, range 173 to 313). All are near the edge of their range.
# * Nationally all five channels are inside their range and reach the certain level.
# * What works against the model: its median for search is 27 percent low (8,628 against a true 11,771), inside a wide range (4,826 to 15,732). The model's return for search is 3.39, the true one 4.62. All channels together: 25,227 against 27,956.
# * True means the simulator's expected orders by week of spend, 27,956 in total. The orders that were actually drawn in the year are in the column tracked (27,818 in total); on that count blogs return 2.40, just above break-even, instead of 2.33.
# * The last-click report shows 35,978 orders, 29 percent more than ads truly caused. It gives search 19,505 (true 11,771) and blogs 4,923 (true 2,088), and it hides video (537 against 1,551) and influencers (1,724 against 4,139).

# %% [markdown]
# ### Response curves and saturation
# * For every channel: the orders it would add in the plan year if its budget were scaled in all regions, calendar kept, as a band from certain to best case, with the true curve of the simulator as a dashed line.
# * The return on the next dollar (marginal ROAS) is the slope of this curve at today's budget, times the order value.

# %%
# response curves by channel with the true curve, and the return on the next dollar
grid = np.linspace(0.0, 2.0, 21)
curves = {}
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
for i, c in enumerate(channels):
    band = np.zeros((len(grid), 3))
    truecurve = np.zeros(len(grid))
    for k, factor in enumerate(grid):
        draws = core.saturate(year[None, :, :, i] * factor, cost[:, None, :, i], halfspend[:, None, :, i]).sum(axis=(1, 2))
        band[k] = np.percentile(draws, [5, 50, 90])
        multiplier = np.ones((4, 5))
        multiplier[:, i] = factor
        truecurve[k] = true_outcome(multiplier)[:, i].sum()
    curves[c] = {'grid': grid.tolist(), 'certain': band[:, 0].tolist(), 'expected': band[:, 1].tolist(), 'best case': band[:, 2].tolist(), 'true': truecurve.tolist()}
    ax[i].fill_between(grid * spendcell[:, i].sum() / 1000, band[:, 0], band[:, 2], color='lightblue', label='certain to best case')
    ax[i].plot(grid * spendcell[:, i].sum() / 1000, band[:, 1], color='tab:blue', label='expected')
    ax[i].plot(grid * spendcell[:, i].sum() / 1000, truecurve, color='black', linestyle='--', linewidth=1, label='true curve')
    ax[i].axvline(spendcell[:, i].sum() / 1000, color='grey', linestyle=':')
    ax[i].set_title(c, fontsize=10)
    ax[i].set_xlabel('budget per year, thousand dollars', fontsize=8)
ax[0].set_ylabel('orders added per year')
ax[0].legend(fontsize=7)
fig.suptitle('Response curves')
plt.tight_layout()
fig.savefig(os.path.join(DOCSPATH, 'response_curves.png'), dpi=110, facecolor='#ffffff')
plt.show()
results['response curves'] = curves

# %%
# function: orders that the next dollar brings on every region-channel budget when its calendar is kept, one value per draw
def next_dollar(plan, cost, halfspend):
    total = plan.sum(axis=0)
    pattern = plan / np.where(total > 0, total, 1.0)[None, :, :]
    return ((halfspend[:, None, :, :] ** 2 / cost[:, None, :, :]) * pattern[None, :, :, :] / (halfspend[:, None, :, :] + plan[None, :, :, :]) ** 2).sum(axis=1)

# %%
# return on the next dollar against the average return, by channel, with the truth
slope = next_dollar(year, cost, halfspend)
marginalcell = slope * ordervalue[None, :, None]
weight = spendcell / spendcell.sum(axis=0, keepdims=True)
marginalchannel = (marginalcell * weight[None, :, :]).sum(axis=1)
step = 0.01
truemarginal = np.zeros(5)
for i in range(5):
    multiplier = np.ones((4, 5))
    multiplier[:, i] = 1.0 + step
    truemarginal[i] = float(((true_outcome(multiplier) - trueadded)[:, i] * ordervalue).sum() / (step * spendcell[:, i].sum()))
topfive = np.sort(dollars.sum(axis=1), axis=0)[-5:].sum(axis=0) / dollars.sum(axis=(0, 1))
marginaltable = level_table(marginalchannel, channels)
marginaltable['average, expected'] = np.median(roaschannel, axis=0)
marginaltable['true next dollar'] = truemarginal
marginaltable['above break-even'] = core.chance_above(marginalchannel, breakeven)
marginaltable['budget share in the five largest weeks'] = topfive
print('sales that the next ad dollar brings, by channel (break-even ' + str(round(breakeven, 2)) + ')')
print(marginaltable.round(2).to_string())
results['marginal roas by channel'] = marginaltable.to_dict()
results['marginal roas by cell'] = {'certain': np.percentile(marginalcell, 5, axis=0).tolist(), 'expected': np.median(marginalcell, axis=0).tolist(), 'best case': np.percentile(marginalcell, 90, axis=0).tolist()}

# %% [markdown]
# #### Reading
# * The next dollar pays back in influencers (5.85, certain 5.01) and social (4.37, certain 4.00) in all draws.
# * It does not pay back in search (1.30) or blogs (0.99): fewer than 1 percent of the draws reach break-even for either (the table shows 0.00 after rounding). Search returns 3.39 on average and 1.30 on the next dollar, because its budget sits on the flat part of its curve. Today's split, which follows the last-click report, puts 58 percent of the money into these two channels.
# * Video is open: 2.47 expected, above break-even in 55 percent of the draws.
# * Against the truth: search 1.30 (true 1.30), social 4.37 (4.57), influencers 5.85 (6.49), blogs 0.99 (1.16) lie inside their ranges. Video does not: the true next dollar is 3.73, above the 95th percentile of 3.54. The chart shows why: the true video curve is nearly straight, and the model bends it too early.
# * For search the true curve runs in the upper half of a wide band; for social and blogs it follows the expected line closely; for influencers it runs along the upper edge.

# %% [markdown]
# ### Carry-over
# * The share of a channel's effect that arrives in the week of the spend and in the weeks after.

# %%
# carry-over by channel: share in the week of the spend, within three weeks, and the half-life
weights = posterior['weights'][thin]
carryrows = {}
for i, c in enumerate(channels):
    first = weights[:, 0, i]
    three = weights[:, :3, i].sum(axis=1)
    carryrows[c] = {'share in the week of the spend': float(np.median(first)), 'low': float(np.percentile(first, 5)), 'high': float(np.percentile(first, 95)), 'share within three weeks': float(np.median(three)), 'true share in the week of the spend': float(truth['weights'][0, i]), 'true share within three weeks': float(truth['weights'][:3, i].sum())}
carrytable = pd.DataFrame(carryrows).T
print(carrytable.round(2).to_string())
results['carry over'] = carrytable.to_dict()

# %% [markdown]
# #### Reading
# * The carry-over by channel is close to the truth for four channels: share of the effect in the week of the spend 0.85 for search (true 0.85), 0.74 for social (0.70), 0.58 for video (0.60), 0.54 for influencers (0.50) and 0.24 for blogs (0.17).
# * Blogs work slowly: only 58 percent of their effect arrives within three weeks (true 55). The model makes them a little faster than they are: the true first-week share of 0.17 lies below the model's range of 0.20 to 0.30. For influencers the truth (0.50) sits on the lower end of the range.

# %% [markdown]
# ### Where the orders come from
# * Expected orders per week split into the baseline (orders that come without ads) and what each channel adds, national, from the mean of the draws.

# %%
# decomposition over time, national
pick = np.arange(0, len(posterior['cost']), 40)
basesum = np.zeros(panel['target'].shape)
mediasum = np.zeros(panel['spend'].shape)
for k in pick:
    base, media = mk.expected_parts(panel, design, posterior['cost'][k], posterior['halfspend'][k], posterior['weights'][k], posterior['level'][k], posterior['gamma'][k] if 'gamma' in posterior else None, posterior['delta'][k] if 'delta' in posterior else None)
    basesum = basesum + base / len(pick)
    mediasum = mediasum + media / len(pick)
fig, ax = plt.subplots(figsize=(11, 3.8))
stack = [basesum.sum(axis=1)] + [mediasum[:, :, i].sum(axis=1) for i in range(5)]
ax.stackplot(weeks, stack, labels=['baseline'] + channels, colors=['lightgrey', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple'])
ax.plot(weeks, panel['target'].sum(axis=1), color='black', linewidth=0.7, label='orders')
ax.set_title('Orders per week by source')
ax.legend(fontsize=7, ncol=7, loc='upper left')
plt.tight_layout()
fig.savefig(os.path.join(DOCSPATH, 'decomposition.png'), dpi=110, facecolor='#ffffff')
plt.show()
truebase = float(truth['baseline'][nweeks - 52:].sum())
print('plan year: baseline ' + str(int(basesum[nweeks - 52:].sum())) + ' orders (true ' + str(int(truebase)) + '), from ads ' + str(int(mediasum[nweeks - 52:].sum())) + ' (true ' + str(int(truth['added'][nweeks - 52:].sum())) + ')')
results['decomposition'] = {'weeks': [str(w)[:10] for w in weeks], 'baseline': basesum.sum(axis=1).tolist(), 'channels': {c: mediasum[:, :, i].sum(axis=1).tolist() for i, c in enumerate(channels)}, 'orders': panel['target'].sum(axis=1).tolist(), 'baseline by region plan year': basesum[nweeks - 52:].sum(axis=0).tolist()}

# %% [markdown]
# #### Reading
# * In the plan year the model puts 94,679 orders into the baseline (true 92,650, 2 percent high) and 25,506 into ads (true 27,818).
# * The difference is the search effect that the model leaves in the baseline.

# %% [markdown]
# ### How much the choices matter
# * Some choices of 02_experiments were close or were made by a rule and not by the folds. The final form is fitted again on all weeks with one choice changed at a time: no softening of the priors, no pooling across regions, one carry-over for all channels, the negative binomial likelihood.
# * Short sampler runs (1,000 warm-up and 800 draws in 4 chains), each with a quick convergence look. Shown: the expected sales per ad dollar by channel in the plan year and the share of orders that come from ads.

# %%
# function: short sampler run of the final form with one choice changed, on all weeks: expected sales per ad dollar by channel, the share of orders from ads and a quick convergence look; cached in a file
def sensitivity_fit(label, change):
    path = os.path.join(RESULTSPATH, 'cache_sensitivity.json')
    stored = {}
    if os.path.exists(path):
        with open(path) as handle:
            stored = json.load(handle)
    if label in stored:
        return stored[label]
    otherpanel, otherdesign, othermodel, otherspec = mk.build_form(table, dict(form, **change), nweeks)
    idata = core.sample_model(othermodel, 800, 1000, 4, 77, 0.95, False)
    draws = core.posterior_arrays(idata, ['cost', 'halfspend'])
    out = mk.plan_outcome(year, draws['cost'], draws['halfspend'])
    row = {'roas': [float(v) for v in np.median((out * ordervalue[None, :, None]).sum(axis=1) / spendcell.sum(axis=0)[None, :], axis=0)], 'share from ads': float(np.median(out.sum(axis=(1, 2)) / orders.sum()))}
    row['convergence'] = core.quick_convergence(idata, ['cost', 'halfspend', 'decay', 'level', 'gamma', 'delta', 'sigma', 'disp', 'cost_centre', 'cost_spread'])
    stored[label] = row
    with open(path, 'w') as handle:
        json.dump(stored, handle)
    return row

# %%
# the final fit next to the refits
choices = {'no softening of the priors': {'soften': 0.0}, 'no pooling across regions': {'pool_cost': 'none'}, 'one carry-over for all channels': {'carry_by': 'all'}, 'negative binomial likelihood': {'likelihood': 'negbin'}}
sensrows = {'final form': {LABELS[c]: float(np.median(roaschannel[:, i])) for i, c in enumerate(channels)}}
sensrows['final form']['share of orders from ads'] = float(np.median(shareads))
for label, change in choices.items():
    fit = sensitivity_fit(label, change)
    sensrows[label] = {LABELS[c]: fit['roas'][i] for i, c in enumerate(channels)}
    sensrows[label]['share of orders from ads'] = fit['share from ads']
    sensrows[label]['largest split R-hat'] = fit['convergence']['largest split R-hat']
    sensrows[label]['divergent draws'] = fit['convergence']['divergent draws']
senstable = pd.DataFrame(sensrows).T
print(senstable.round(3).to_string())
shift = (senstable[[LABELS[c] for c in channels]].iloc[1:] / senstable[[LABELS[c] for c in channels]].iloc[0] - 1).abs()
print('largest change of a channel against the final form: ' + str(round(100 * float(shift.max().max()), 1)) + ' percent (' + shift.max(axis=1).idxmax() + ', ' + shift.max(axis=0).idxmax() + ')')
print('error of a median of the final form from sampling alone, sales per ad dollar: ' + ', '.join([LABELS[c] + ' ' + str(round(float(1.2533 * roaschannel[:, i].std() / np.sqrt(saved['convergence']['smallest bulk sample size'])), 3)) for i, c in enumerate(channels)]))
results['sensitivity'] = senstable.to_dict()

# %% [markdown]
# #### Reading
# * Softening does not move the answer: without it no channel changes by more than 2 percent (search 3.33 against 3.39). The data overrule the softened prior centres.
# * No pooling changes little as well (at most blogs, 2.69 against 2.60).
# * Two choices matter for search and blogs. With one carry-over for all channels search falls to 2.61 and blogs to 1.79 (-31 percent, the largest change). With the negative binomial search rises to 4.04 and blogs fall to 2.37.
# * Social, video and influencers stay within about 10 percent under every choice (social 5.54 to 6.17, video 4.24 to 4.45, influencers 6.70 to 7.09).
# * The refits pass the quick convergence look (split R-hat at most 1.009; 0 to 13 divergent draws, the 13 with the negative binomial). The sampling error of a median of the final form is at most 0.033, far below these differences.
# * This agrees with the grades for social, video, influencers and search. Blogs are graded solid by the width of their range (0.34), but their average falls below break-even under two of the four other choices (1.79 and 2.37 against 2.38) and their certain profit is negative: treat the blogs average as a fair estimate, not a solid one.

# %% [markdown]
# ### Budget: published guidance
# * The published tools (Meridian, Robyn, PyMC-Marketing) share one rule, equal marginal return: money moves to the budget whose next dollar brings the most, until the next dollar brings the same everywhere, inside limits around today's spend. Every budget keeps its calendar.
# * Traditional rules are scored next to it: today's plan (a share of sales by region, a channel split that leans on the last-click report), following the last-click report to the letter, the same amount for every channel, and shares in proportion to the orders added.

# %%
# print the published allocation guidance with links
with open(os.path.join(DOCSPATH, 'allocation_references.json')) as handle:
    guidance = json.load(handle)
for row in guidance['references']:
    print(row['source'] + '. ' + row['topic'] + ': ' + row['says'] + ' ' + row['url'])

# %%
# function: score one plan (yearly dollars by region and channel) with every draw: orders, sales and profit from ads, the gain against today's plan draw by draw, the money moved, and the same under the true curves
def score_plan(amount):
    plan = patterns * amount[None, :, :]
    out = mk.plan_outcome(plan, cost, halfspend)
    profit = (out * value[None, :, None]).sum(axis=(1, 2)) - amount.sum()
    gain = profit - baseprofit
    trueout = true_outcome(amount / np.where(spendcell > 0, spendcell, 1.0))
    trueprofit = float((trueout * value[:, None]).sum() - amount.sum())
    row = {'budget': float(amount.sum()), 'orders from ads': float(np.median(out.sum(axis=(1, 2)))), 'sales per ad dollar': float(np.median((out * ordervalue[None, :, None]).sum(axis=(1, 2)) / amount.sum())), 'profit expected': float(np.median(profit))}
    row.update({'gain certain': float(np.percentile(gain, 5)), 'gain expected': float(np.median(gain)), 'gain best case': float(np.percentile(gain, 90)), 'worst draw': float(gain.min()), 'share of draws with a gain': float((gain > 0).mean())})
    row['share of budget moved'] = float(np.abs(amount - spendcell).sum() / 2 / spendcell.sum())
    row['largest week against the largest seen'] = float((plan / np.where(seen > 0, seen, 1.0)[None, :, :]).max())
    row['true gain'] = trueprofit - truebaseprofit
    row['true orders from ads'] = float(trueout.sum())
    return row

# %%
# function: split a total by equal marginal return of profit, every region-channel budget inside a room around today's (None: between zero and twice today's)
def model_plan(total, room):
    lower = np.zeros(20) if room is None else (1.0 - room) * flatspend * total / flatspend.sum()
    upper = 2.0 * flatspend * total / flatspend.sum() if room is None else (1.0 + room) * flatspend * total / flatspend.sum()
    amount = core.allocate_budget(flatpattern, total, lower, upper, flatcost[search], flathalf[search], 2000)
    return amount.reshape(4, 5)

# %% [markdown]
# ### Budget plans side by side
# * All plans spend the same total as today, so a gain in profit is a gain in margin from ads. The model plans maximise expected profit: the cost of an order is divided by its value in the region.
# * Shown per plan: budget, orders and sales per ad dollar, the profit gain per year against today in three levels, the worst draw, the share of draws with a gain, the share of the budget moved, how far the largest week goes beyond the largest week seen, and the gain under the true curves.

# %%
# today's plan, traditional rules and model plans
total = np.where(spendcell > 0, spendcell, 1.0)
patterns = dollars / total[None, :, :]
seen = np.stack([mk.wide(table, 'spend_' + c) for c in channels], axis=2).max(axis=0)
flatspend = spendcell.reshape(20)
flatpattern = patterns.reshape(52, 20)
flatcost = (cost / value[None, :, None]).reshape(len(cost), 20)
flathalf = halfspend.reshape(len(cost), 20)
search = np.arange(0, len(cost), 6)
baseout = mk.plan_outcome(dollars, cost, halfspend)
baseprofit = (baseout * value[None, :, None]).sum(axis=(1, 2)) - spendcell.sum()
truebaseprofit = float((trueadded * value[:, None]).sum() - spendcell.sum())
budget = float(spendcell.sum())
regionshare = spendcell.sum(axis=1) / budget
plans = {'today: share of sales by region, channels by last-click': spendcell}
plans['follow the last-click report to the letter'] = regionshare[:, None] * budget * (lastclick / lastclick.sum())[None, :]
plans['same amount for every channel'] = regionshare[:, None] * budget * np.full((1, 5), 0.2)
plans['in proportion to orders added'] = budget * np.median(added, axis=0) / np.median(added, axis=0).sum()
plans['model plan A: every budget within 30 percent'] = model_plan(budget, 0.3)
plans['model plan B: every budget within 60 percent'] = model_plan(budget, 0.6)
plans['model plan C: between zero and twice today'] = model_plan(budget, None)
plantable = pd.DataFrame({name: score_plan(amount) for name, amount in plans.items()}).T
print(plantable[['budget', 'orders from ads', 'sales per ad dollar', 'gain certain', 'gain expected', 'gain best case', 'worst draw', 'share of draws with a gain', 'share of budget moved', 'largest week against the largest seen', 'true gain']].round(3).to_string())
print('profit from ads today, after ad cost: expected ' + str(int(np.median(baseprofit))) + ' dollars per year, true ' + str(int(truebaseprofit)))
results['plans'] = plantable.to_dict()
results['plan amounts'] = {name: amount.tolist() for name, amount in plans.items()}
results['profit today'] = {'expected': float(np.median(baseprofit)), 'certain': float(np.percentile(baseprofit, 5)), 'best case': float(np.percentile(baseprofit, 90)), 'true': truebaseprofit}

# %%
# budget by channel and by region under every plan, in thousand dollars
bychannel = pd.DataFrame({name: amount.sum(axis=0) / 1000 for name, amount in plans.items()}, index=channels).T
byregion = pd.DataFrame({name: amount.sum(axis=1) / 1000 for name, amount in plans.items()}, index=regions).T
print(bychannel.round(1).to_string())
print(byregion.round(1).to_string())
change = plans['model plan A: every budget within 30 percent'] / np.where(spendcell > 0, spendcell, 1.0) - 1.0
print('model plan A, change of every budget in percent (rows regions, columns channels)')
print(pd.DataFrame(100 * change, index=regions, columns=channels).round(0).to_string())
results['plans by channel'] = bychannel.to_dict()
results['plans by region'] = byregion.to_dict()

# %% [markdown]
# #### Reading
# * Plan A, the applied policy, moves 12.4 percent of the budget and gains in every draw: certain 72,188, expected 91,449, best case 106,460 dollars of profit a year, on 488,332 dollars of profit from ads today. Under the true curves it gains 104,729, inside the range.
# * What it does: search falls from 265 to 214 thousand dollars and blogs from 92 to 67; social rises from 158 to 205, influencers from 59 to 77 and video from 41 to 53. Between regions little moves (Quebec 158 to 147, British Columbia 92 to 101).
# * More room gains more and leans more on spend the model has not seen: plan B (within 60 percent) expects 154,669 (certain 116,968, true 174,562), plan C (zero to twice today) 199,810 (certain 134,107, true 218,151) with weeks at twice the largest week seen.
# * Following the last-click report to the letter loses money: expected -111,154, a loss in every draw, and -122,008 under the true curves.
# * A rule of thumb gains more than the limited rule here: shares in proportion to orders added gain 124,783 expected against 91,449 (certain 98,335, true 138,894) for 14.6 percent of the budget moved. It is not held to limits and takes a budget to 1.83 times its largest week seen, against 1.30 for plan A.
# * The same amount for every channel is a coin flip for the model (-6,261 expected, a gain in 43.6 percent of the draws) and gains 65,816 under the truth, above the model's best case. That plan takes a budget to 7.5 times its largest week seen: far outside what was seen, the model cannot be trusted.
# * All three model plans gain more under the truth than the model expects: the model is cautious about search.

# %% [markdown]
# ### The same profit for less, and the size of the budget
# * The least budget that is expected to bring today's margin from ads, with every budget inside 30 percent, and the certain version that holds it in 95 percent of the draws.
# * The size of the budget, apart from the split: the total is swept from 60 to 160 percent of today's, once with today's mix scaled and once with the split improved inside 30 percent. Profit is margin from ads minus the budget.

# %%
# least budget for today's margin, and the sweep of the total
basemargin = baseprofit + budget
least = core.budget_for_outcome(flatpattern, float(basemargin.mean()), 0.7 * flatspend, 1.3 * flatspend, flatcost[search], flathalf[search], budget / 2000)
holding = core.budget_holding_outcome(flatpattern, basemargin[search], 0.7 * flatspend, 1.3 * flatspend, flatcost[search], flathalf[search], budget / 2000, 0.95)
print('least budget expected to hold today\'s margin from ads: ' + str(int(least.sum())) + ' dollars, ' + str(round(100 * (1 - least.sum() / budget), 1)) + ' percent below today; to hold it in 95 percent of the draws: ' + str(int(holding.sum())) + ' dollars, ' + str(round(100 * (1 - holding.sum() / budget), 1)) + ' percent below')
totals = np.linspace(0.6, 1.6, 11) * budget
sizeonly = core.budget_sweep(flatpattern, totals, flatspend, 0, seen.reshape(20), flatcost[search], flathalf[search], 1.0, 600)
withrule = core.budget_sweep(flatpattern, totals, flatspend, 0.3, seen.reshape(20), flatcost[search], flathalf[search], 1.0, 600)
columns = ['against as spent', 'profit certain', 'profit expected', 'profit best case', 'profit gain certain', 'profit gain expected', 'share of draws better than as spent', 'inputs beyond the largest period seen']
print('today\'s mix, scaled')
print(sizeonly[columns].round(2).to_string(index=False))
print('split improved inside 30 percent')
print(withrule[columns].round(2).to_string(index=False))
safe = withrule[withrule['share of draws better than as spent'] >= 0.95]
bestsize = safe.loc[safe['profit expected'].idxmax()] if len(safe) > 0 else None
if bestsize is not None:
    print('size by the rule (largest expected profit among totals that beat today in 95 percent of the draws): ' + str(round(float(bestsize['against as spent']), 2)) + ' times today, budget ' + str(int(bestsize['budget'])) + ', profit gain certain ' + str(int(bestsize['profit gain certain'])) + ', expected ' + str(int(bestsize['profit gain expected'])))
    sizeamount = np.array([bestsize['amount ' + str(k)] for k in range(20)]).reshape(4, 5)
    plans['model plan D: size by profit, split within 30 percent'] = sizeamount
    sizerow = score_plan(sizeamount)
    print('plan D scored: budget ' + str(int(sizerow['budget'])) + ', gain certain ' + str(int(sizerow['gain certain'])) + ', expected ' + str(int(sizerow['gain expected'])) + ', best case ' + str(int(sizerow['gain best case'])) + ', share of draws with a gain ' + str(round(sizerow['share of draws with a gain'], 3)) + ', true gain ' + str(int(sizerow['true gain'])) + ', largest week against the largest seen ' + str(round(sizerow['largest week against the largest seen'], 2)))
    results['plan D'] = sizerow
    results['plan amounts']['model plan D: size by profit, split within 30 percent'] = sizeamount.tolist()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for k, (sweep, label) in enumerate([(sizeonly, 'today\'s mix, scaled'), (withrule, 'split improved inside 30 percent')]):
    ax[k].fill_between(sweep['budget'] / 1000, sweep['profit certain'] / 1000, sweep['profit best case'] / 1000, color='lightblue', label='certain to best case')
    ax[k].plot(sweep['budget'] / 1000, sweep['profit expected'] / 1000, color='tab:blue', label='expected')
    ax[k].axvline(budget / 1000, color='grey', linestyle=':', label='today')
    ax[k].set_title(label, fontsize=10)
    ax[k].set_xlabel('budget per year, thousand dollars')
ax[0].set_ylabel('profit from ads, thousand dollars')
ax[0].legend(fontsize=7)
fig.suptitle('Profit against the size of the budget')
plt.tight_layout()
fig.savefig(os.path.join(DOCSPATH, 'budget_size.png'), dpi=110, facecolor='#ffffff')
plt.show()
results['least budget'] = {'expected': float(least.sum()), 'certain': float(holding.sum())}
results['size today mix'] = sizeonly.to_dict(orient='list')
results['size with rule'] = withrule.to_dict(orient='list')

# %% [markdown]
# #### Reading
# * The same margin for less: with the split improved, today's margin from ads is expected at 536,841 dollars, 12.8 percent below today; to hold it in 95 percent of the draws, at 552,241 dollars, 10.3 percent below.
# * With today's mix a larger budget is not a safe bet: no larger total beats today in 95 percent of the draws (1.1 times: 74 percent), and expected profit is flat around today's total (+2,857 at 1.1 times). More money into the same mix does not pay.
# * With the split improved every total from 0.9 to 1.6 times beats today in all draws, and 0.8 times in nearly all (printed as 1.00). Expected profit peaks at 1.3 times (603,865) and is flat from 1.2 to 1.4; the certain level peaks at 1.2 times (425,783).
# * Plan D, the size by the rule: a budget of 800,796 dollars, gain certain 80,811, expected 110,670, best case 136,018; 152,470 under the true curves. Its largest week is 1.69 times the largest week seen.
# * The sweeps are scored on every sixth draw, so their row at today's total differs slightly from the plan table (profit today 490,665 against 488,332, gain of the careful split 90,817 against 91,449).
# * Plan D adds 184,799 dollars of budget and 19,221 dollars of expected gain to plan A. Most of the gain comes from the split; the size is the second step, to be taken in stages with a refit after each.

# %% [markdown]
# ### Checks before a plan is reported
# * Every fixed-total plan spends exactly the budget, the applied plan stays inside its limits and gains in at least 95 percent of the draws, a wider limit never gains less than a narrower one, and the true gain lies between the certain level and the best case.

# %%
# checks of the plans as facts
names = list(plantable.index)
plana = plans['model plan A: every budget within 30 percent']
checks = {}
checks['every fixed-total plan spends the budget'] = bool(all(abs(plans[name].sum() - budget) < 1.0 for name in names))
checks['plan A inside 30 percent'] = bool((plana <= 1.3 * spendcell + 1.0).all() and (plana >= 0.7 * spendcell - 1.0).all())
checks['plan A gains in at least 95 percent of the draws'] = bool(plantable.loc[names[4], 'share of draws with a gain'] >= 0.95)
checks['wider limits never gain less (expected)'] = bool(plantable.loc[names[4], 'gain expected'] <= plantable.loc[names[5], 'gain expected'] + 1.0 and plantable.loc[names[5], 'gain expected'] <= plantable.loc[names[6], 'gain expected'] + 1.0)
checks['true gain of plan A between certain and best case'] = bool(plantable.loc[names[4], 'gain certain'] <= plantable.loc[names[4], 'true gain'] <= plantable.loc[names[4], 'gain best case'])
checks['no model plan puts a budget to zero'] = bool((plans[names[4]] > 0).all() and (plans[names[5]] > 0).all())
for key, passed in checks.items():
    print(key + ': ' + str(passed))
results['checks'] = checks

# %% [markdown]
# #### Reading
# * All six checks hold. The true gain of plan A lies between its certain level and its best case.

# %%
# save the results and the data behind the dashboard: thinned draws of the curves, the calendar of the plan year, order values and the plans
show = np.arange(0, len(cost), 3)
dashboard = {'regions': regions, 'channels': channels, 'labels': mk.LABELS, 'margin': margin, 'order value': ordervalue.tolist(), 'weekly spend': np.round(dollars, 0).tolist(), 'cost': np.round(cost[show], 4).tolist(), 'halfspend': np.round(halfspend[show], 2).tolist(), 'orders by region': orders.sum(axis=0).tolist(), 'sales by region': sales.sum(axis=0).tolist(), 'plans': {name: np.round(amount, 0).tolist() for name, amount in plans.items()}, 'seen': seen.tolist(), 'last click': lastclickcell.tolist(), 'period': pd.Timestamp(weeks[nweeks - 52]).strftime('%b %Y') + ' to ' + pd.Timestamp(weeks[-1]).strftime('%b %Y')}
with open(os.path.join(RESULTSPATH, 'dashboard_data.json'), 'w') as handle:
    json.dump(dashboard, handle)
with open(os.path.join(RESULTSPATH, '04_results_and_budget.json'), 'w') as handle:
    json.dump(results, handle, indent=1, default=float)
print('saved the results and the dashboard data: ' + str(len(show)) + ' draws of the curves for 20 budgets')

# %% [markdown]
# ### Summary
# * Today: 615,997 dollars of ads (4.9 percent of sales), split by sales across regions and by last-click reports across channels. The model puts the profit from ads at 488,332 dollars a year after ad cost (true 607,528); ads bring 20.9 percent of orders.
# * What each channel adds: influencers 7.09 dollars of sales per ad dollar, social 5.58, video 4.43, search 3.39 (uncertain, 1.89 to 5.42), blogs 2.60, against a break-even of 2.38. The truth is inside the range for 17 of 20 regional budgets and for all five channels nationally.
# * Where the next dollar works: influencers 5.85 and social 4.37; not in search (1.30) and blogs (0.99), which hold 58 percent of today's budget. The last-click report says the opposite.
# * The plan: keep the total and the calendar, move 12.4 percent of the budget from search and blogs to social, influencers and video, every budget within 30 percent. Certain 72,188, expected 91,449, best case 106,460 dollars more profit a year; 104,729 under the true curves.
# * The direction beyond: with more room the same rule reaches 154,669 (within 60 percent); with a budget 1.3 times today's on top of the careful split, 110,670.
# * What could make it wrong: the total effect of search is a hypothesis (median 27 percent below the truth here); the next dollar of video is open (55 percent); the averages of search and blogs depend on the carry-over and the likelihood; the data are simulated.
# * First test: video in one region (raise it for eight weeks, the other regions as comparison), then search.
# * Goal of this notebook: met. 17 of 20 truths inside the ranges, plan A gains in all draws.
