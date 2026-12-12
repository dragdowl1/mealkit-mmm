# %% [markdown]
# ### The final model
# * Company: NorthPlate, a fictional Canadian meal-kit delivery company (simulated data).
# * The form was chosen in 02_experiments on time-ordered folds. This notebook fits it with the NUTS sampler, proves convergence, scores the test weeks once, and then fits the same form on all weeks for production.
#
# #### Goal in numbers
# * Convergence of every parameter: R-hat at most 1.01, effective sample size at least 2,000 in bulk and tail, no divergent draws, no draws at the maximum tree depth, energy diagnostic above 0.3 in every chain.
# * Fit: share of region-weeks inside the 90 percent predictive interval between 85 and 95 percent; the standardised misses stationary (ADF p below 0.05, KPSS p above 0.05).
# * Test: the last 26 weeks are scored once, next to the baselines. The model has to beat the best baseline in loss and WAPE, and its test loss may be at most 1.0 above its training loss (the gate of 02_experiments).

# %%
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss

# %%
# paths, the project modules and the chosen form
warnings.filterwarnings('ignore')
ROOTPATH = os.path.dirname(os.getcwd())
DATAPATH = os.path.join(ROOTPATH, 'data')
RESULTSPATH = os.path.join(ROOTPATH, 'results')
MODELPATH = os.path.join(ROOTPATH, 'models')
DOCSPATH = os.path.join(ROOTPATH, 'docs')
sys.path.insert(0, os.path.join(ROOTPATH, 'engine'))
import mmm_core as core
import mealkit_mmm as mk
channels = mk.CHANNELS
regions = mk.REGIONS
ntest = 26
with open(os.path.join(RESULTSPATH, '02_experiments.json')) as handle:
    experiments = json.load(handle)
form = experiments['chosen form']
results = {}
print('chosen form: ' + json.dumps(form))

# %% [markdown]
# ### Data
# * Features: weekly spend of five channels by region in dollars, and the controls the experiments kept. Target: weekly orders by region.

# %%
# load the modelling table and split off the test weeks
table = mk.load_table(os.path.join(DATAPATH, 'model', 'model_table.csv'))
weeks = np.sort(table['week'].unique())
ndev = len(weeks) - ntest
panel, design, model, spec = mk.build_form(table, form, ndev)
print('x_train ' + str(panel['spend'][:ndev].shape) + ' (weeks, regions, channels), y_train ' + str(panel['target'][:ndev].shape) + ', until ' + str(weeks[ndev - 1])[:10])
print('x_test ' + str(panel['spend'][ndev:].shape) + ', y_test ' + str(panel['target'][ndev:].shape) + ', from ' + str(weeks[ndev])[:10])
print('features: spend of ' + ', '.join(channels) + '. controls: ' + ', '.join(form['controls']))
print('x_train[0] Ontario ' + str(panel['spend'][0, 0].tolist()) + ', y_train[0] Ontario ' + str(int(panel['target'][0, 0])))
print('free parameters of the model: ' + str(int(sum(np.prod(value.shape.eval()) for value in model.free_RVs))))

# %% [markdown]
# ### Fit on the building weeks
# * Four chains of NUTS (Hamiltonian Monte Carlo), 2,000 warm-up and 3,000 kept draws each. The short fits of 02_experiments had divergent draws at a target acceptance of 0.9 (94 over the four fold fits) and a split R-hat of up to 1.088, so the final fit uses 0.99 (smaller steps).

# %%
# sample the chosen form on the building weeks
idata = core.sample_model(model, 3000, 2000, 4, 2026, 0.99, False)
names = [name for name in ['cost_centre', 'cost_spread', 'cost_offset', 'half_centre', 'cost_log', 'half_log', 'decay', 'level', 'gamma', 'delta', 'sigma', 'disp'] if name in idata['posterior']]
print('sampled parameters: ' + ', '.join(names))

# %%
# function: convergence table of a fit over the named parameters, using the first draws of every chain only when asked
def convergence_row(idata, names, first):
    part = idata['posterior'].to_dataset()[names].isel(draw=slice(0, first))
    summary = az.summary(part)
    stats = idata['sample_stats'].to_dataset().isel(draw=slice(0, first))
    row = {'draws per chain': first, 'largest R-hat': float(summary['r_hat'].max()), 'smallest bulk sample size': float(summary['ess_bulk'].min()), 'smallest tail sample size': float(summary['ess_tail'].min())}
    row['divergent draws'] = int(stats['diverging'].to_numpy().sum())
    row['draws at maximum tree depth'] = int(stats['reached_max_treedepth'].to_numpy().sum())
    row['smallest energy diagnostic'] = float(mk.energy_bfmi(stats['energy'].to_numpy()).min())
    row['largest error of a mean, in posterior standard deviations'] = float((summary['mcse_mean'] / summary['sd']).max())
    return row, summary

# %% [markdown]
# ### Convergence
# * The checks of the goal over every parameter, and the same checks with only the first draws of each chain, to show at how many draws the limits are met.

# %%
# convergence table by number of draws
rows = []
for first in [500, 1000, 2000, 3000]:
    row, summary = convergence_row(idata, names, first)
    rows.append(row)
convergence = pd.DataFrame(rows).set_index('draws per chain')
print(convergence.T.to_string(float_format=lambda v: str(round(v, 4))))
full = rows[-1]
passed = bool(full['largest R-hat'] <= 1.01 and full['smallest bulk sample size'] >= 2000 and full['smallest tail sample size'] >= 2000 and full['divergent draws'] == 0 and full['draws at maximum tree depth'] == 0 and full['smallest energy diagnostic'] > 0.3)
print('all convergence limits of the goal met: ' + str(passed))
worst = summary.sort_values('ess_bulk').head(5)[['mean', 'sd', 'ess_bulk', 'ess_tail', 'r_hat']]
print('the five parameters with the smallest bulk sample size')
print(worst.round(3).to_string())
results['convergence building fit'] = dict(full, passed=passed)
results['convergence by draws'] = convergence.to_dict()

# %% [markdown]
# #### Reading
# * All limits of the goal are met with 3,000 draws per chain: largest R-hat 1.0014, smallest effective sample size 2,666 in bulk and 2,638 in tail, no divergent draws, no draws at the maximum tree depth, energy diagnostic 0.85.
# * With 2,000 draws the sample size was still below the goal (1,793); the full run leaves room.
# * The partially pooled form, which did not converge in the short runs of 02_experiments, converges with the longer warm-up and the smaller steps.
# * The slowest parameter is the shared centre of the search cost (2,666 effective draws), followed by baseline levels.
# * The error of a posterior mean from sampling alone is at most 0.021 posterior standard deviations.

# %% [markdown]
# ### Trace plots
# * One row per parameter in business units: the density of the draws of every chain on the left, the path of the draws on the right. The densities must lie on top of each other and every path must be a level band.
# * Shown: the cost per order at low spend by channel in Ontario, the half-saturation spend by channel in Ontario, the carry-over decay by channel, the spread of the cost between regions, and the noise of each region. The largest gap between chain means over all parameters is printed in posterior standard deviations.

# %%
# trace plots and the largest gap between chains
posterior = idata['posterior']
tracerows = []
for i, c in enumerate(channels):
    tracerows.append(('cost per order at low spend, ' + c + ', Ontario', posterior['cost'].to_numpy()[:, :, 0, i]))
for i, c in enumerate(channels):
    tracerows.append(('half-saturation spend per week, ' + c + ', Ontario', posterior['halfspend'].to_numpy()[:, :, 0, i]))
decay = posterior['decay'].to_numpy()
for i in range(decay.shape[2]):
    tracerows.append(('carry-over decay' + (', ' + channels[i] if decay.shape[2] > 1 else ', all channels'), decay[:, :, i]))
if 'cost_spread' in posterior:
    for i, c in enumerate(channels):
        tracerows.append(('spread of the cost between regions, ' + c, posterior['cost_spread'].to_numpy()[:, :, i]))
gaps = []
halves = []
for name in names:
    values = posterior[name].to_numpy()
    flat = values.reshape(values.shape[0], values.shape[1], -1)
    spread = flat.reshape(-1, flat.shape[2]).std(axis=0)
    gaps.append(float(((flat.mean(axis=1).max(axis=0) - flat.mean(axis=1).min(axis=0)) / spread).max()))
    middle = flat.shape[1] // 2
    halves.append(float((np.abs(flat[:, :middle].mean(axis=1) - flat[:, middle:].mean(axis=1)) / spread).max()))
print('largest gap between chain means: ' + str(round(max(gaps), 3)) + ' posterior standard deviations, between the halves of a chain: ' + str(round(max(halves), 3)))
core.plot_traces(tracerows, os.path.join(DOCSPATH, 'trace_plots.png'))
results['chain gaps'] = {'between chains': max(gaps), 'between halves': max(halves)}

# %% [markdown]
# #### Reading
# * The chain means differ by at most 0.121 posterior standard deviations, the two halves of a chain by at most 0.124: the chains agree and do not drift.
# * The densities of the four chains lie on top of each other and the paths are level bands.
# * Single high draws in the half-saturation rows appear in every chain: long right tails are the shape of that posterior, not a fault of the sampler.

# %% [markdown]
# ### What the data moved: prior against posterior
# * For every channel the prior centre next to the posterior median and its 90 percent range. Where the posterior sits on the prior, the data said little.

# %%
# prior centres against the posterior
prior = mk.make_prior(form['soften'])
costcentre = design['blended'] * prior['cost_ratio']
rows = {}
for i, c in enumerate(channels):
    cost = posterior['cost'].to_numpy()[:, :, :, i].reshape(-1, len(regions))
    national = cost.mean(axis=1)
    half = posterior['halfspend'].to_numpy()[:, :, :, i].reshape(-1, len(regions)) / design['scale'][None, :, i]
    k = i if decay.shape[2] > 1 else 0
    rows[c] = {'cost prior centre': costcentre, 'cost median': float(np.median(national)), 'cost low': float(np.percentile(national, 5)), 'cost high': float(np.percentile(national, 95)), 'half prior centre': prior['half_median'], 'half median': float(np.median(half[:, 0])), 'half low': float(np.percentile(half[:, 0], 5)), 'half high': float(np.percentile(half[:, 0], 95)), 'decay prior mean': 0.25, 'decay median': float(np.median(decay[:, :, k])), 'decay low': float(np.percentile(decay[:, :, k], 5)), 'decay high': float(np.percentile(decay[:, :, k], 95))}
priortable = pd.DataFrame(rows).T
print('cost: dollars per order at low spend, mean over regions. half: half-saturation as a share of the largest weekly spend per head seen. decay: share of the effect carried to the next week')
print(priortable.round(2).to_string())
priorwidth = float(np.exp(1.645 * prior['cost_sigma']) - np.exp(-1.645 * prior['cost_sigma']))
priortable['cost range against prior range'] = (priortable['cost high'] - priortable['cost low']) / (costcentre * priorwidth)
print('width of the 90 percent range of the cost, posterior over prior: ' + ', '.join([c + ' ' + str(round(float(priortable.loc[c, 'cost range against prior range']), 2)) for c in channels]))
if 'delta' in posterior:
    delta = posterior['delta'].to_numpy().reshape(-1, len(form['controls']))
    effects = pd.DataFrame({'effect of one standard deviation on the baseline, percent': 100 * (np.exp(np.median(delta, axis=0)) - 1), 'low': 100 * (np.exp(np.percentile(delta, 5, axis=0)) - 1), 'high': 100 * (np.exp(np.percentile(delta, 95, axis=0)) - 1)}, index=form['controls'])
    print(effects.round(2).to_string())
    results['control effects'] = effects.to_dict()
results['prior against posterior'] = priortable.to_dict()

# %% [markdown]
# #### Reading
# * The data decided for influencers and social: the 90 percent range of their cost is 0.09 and 0.19 of the prior's range. Video is in between (0.30).
# * The data said little about the cost of search (0.83) and blogs (0.67): their cost per order at low spend runs from 4.83 to 34.79 and from 6.75 to 31.11 dollars. For these two the average effect leans on the prior. What the next dollar brings depends on cost and half-saturation together and is checked in 04_results_and_budget.
# * All cost medians lie above the prior centre of 7.28: even the softened prior expected cheaper orders than the data show.
# * Carry-over differs by channel: search fades fastest (decay 0.13), then social (0.27), video (0.41), influencers (0.49) and blogs (0.77). The data moved video, influencers and blogs clearly away from the prior mean of 0.25 (their ranges exclude it). Search has a lower median, but its range of 0.03 to 0.30 still includes 0.25; social stayed at the prior.
# * Controls, per standard deviation: search interest +7.2 percent on the baseline, promotion discount +7.0, holidays -2.3, competitor promotions -2.1, school breaks -1.9. No range includes zero.

# %% [markdown]
# ### Fit on the building weeks and error analysis
# * WAPE and loss of the mean over the draws, the share of variation explained, and the share of region-weeks inside the 90 percent predictive interval.
# * Standardised misses: stationary, and unrelated to the week before.
# * Errors by region, by year, and in weeks with a price promotion against weeks without.

# %%
# fit, calibration and errors on the building weeks
rng = np.random.default_rng(7)
mudraws = core.draws_of(idata, 'mu')
noisename = 'disp' if form['likelihood'] == 'negbin' else 'sigma'
noise = core.draws_of(idata, noisename)
keep = rng.choice(len(mudraws), size=2000, replace=False)
simulated = mk.predictive_draws(mudraws[keep], noise[keep], form['likelihood'], rng)
mu = mudraws.mean(axis=0)
actual = panel['target']
low = np.percentile(simulated, 5, axis=0)
high = np.percentile(simulated, 95, axis=0)
inside = (actual >= low) & (actual <= high)
fitall = mk.score_block(panel, mu, 0, ndev)
fityear = mk.score_block(panel, mu, ndev - 52, ndev)
explained = float(1 - ((actual[:ndev] - mu[:ndev]) ** 2).sum() / ((actual[:ndev] - actual[:ndev].mean(axis=0)) ** 2).sum())
print('building weeks: loss ' + str(round(fitall['loss'], 3)) + ', WAPE ' + str(round(100 * fitall['wape'], 2)) + ' percent; last 52 weeks: loss ' + str(round(fityear['loss'], 3)) + ', WAPE ' + str(round(100 * fityear['wape'], 2)) + ' percent')
print('share of variation explained within regions ' + str(round(100 * explained, 1)) + ' percent, share inside the 90 percent interval ' + str(round(100 * float(inside[:ndev].mean()), 1)) + ' percent')
miss = (actual[:ndev] - mu[:ndev]) / np.sqrt(mu[:ndev])
for g, region in enumerate(regions):
    print(region + ': loss ' + str(round(fitall['loss by market'][g], 3)) + ', WAPE ' + str(round(100 * fitall['wape by market'][g], 2)) + ' percent, ADF p ' + str(round(adfuller(miss[:, g])[1], 4)) + ', KPSS p ' + str(round(kpss(miss[:, g], regression='c', nlags='auto')[1], 3)) + ', correlation with the week before ' + str(round(float(np.corrcoef(miss[1:, g], miss[:-1, g])[0, 1]), 2)))
years = pd.to_datetime(weeks[:ndev]).year
for year in np.unique(years):
    rows = np.nonzero(years == year)[0]
    print(str(year) + ': loss ' + str(round(core.deviance(actual[rows], mu[rows]), 3)) + ', WAPE ' + str(round(100 * core.wape(actual[rows], mu[rows]), 2)) + ' percent')
promo = mk.wide(table, 'promo_discount')[:ndev] > 0
print('weeks with a price promotion: loss ' + str(round(core.deviance(actual[:ndev][promo], mu[:ndev][promo]), 3)) + ', WAPE ' + str(round(100 * core.wape(actual[:ndev][promo], mu[:ndev][promo]), 2)) + ' percent; without: loss ' + str(round(core.deviance(actual[:ndev][~promo], mu[:ndev][~promo]), 3)) + ', WAPE ' + str(round(100 * core.wape(actual[:ndev][~promo], mu[:ndev][~promo]), 2)) + ' percent')
results['fit building weeks'] = {'loss': fitall['loss'], 'wape': fitall['wape'], 'loss last 52': fityear['loss'], 'wape last 52': fityear['wape'], 'explained': explained, 'inside 90': float(inside[:ndev].mean())}

# %% [markdown]
# #### Reading
# * Building weeks: loss 1.27, WAPE 3.75 percent; the last 52 weeks 1.43 and 3.96 percent. The model explains 89.1 percent of the variation within regions.
# * 92.4 percent of the region-weeks lie inside the 90 percent interval: inside the goal of 85 to 95 percent, slightly wide.
# * The standardised misses are stationary in every region (ADF p 0.0, KPSS p 0.1) and hardly related to the week before (correlation at most 0.11).
# * By region the WAPE is 3.3 percent in Ontario and 4.2 to 4.5 percent in the two smallest regions, where counting noise weighs more. By year the loss lies between 0.97 and 1.59, highest in 2025.
# * Weeks with a price promotion are fitted as well as the others (loss 1.25 against 1.27).

# %% [markdown]
# ### The test weeks, scored once
# * The 26 weeks after the building window, next to the three baselines of 02_experiments.
# * The forecast knows the planned spend and the controls of the test weeks. Search interest is measured, not planned: a second score holds it at its usual level, as a forecast made in advance would have to.

# %%
# function: forecasts of the three baselines fitted on the building weeks, as arrays of weeks by regions
def baseline_forecasts(ntrain):
    orders = panel['target']
    spend = panel['spend'].sum(axis=2)
    position = np.arange(len(weeks)) / ntrain
    basis = np.column_stack([np.ones(len(weeks)), position, core.season_basis(weeks, 2)])
    out = {'mean of the last four weeks': np.tile(orders[ntrain - 4:ntrain].mean(axis=0), (len(weeks), 1))}
    trendfit = np.zeros(orders.shape)
    linefit = np.zeros(orders.shape)
    for g in range(len(regions)):
        trendfit[:, g] = np.exp(basis.dot(np.linalg.lstsq(basis[:ntrain], np.log(orders[:ntrain, g]), rcond=None)[0]))
        line = np.column_stack([np.ones(len(weeks)), spend[:, g]])
        linefit[:, g] = np.maximum(line.dot(np.linalg.lstsq(line[:ntrain], orders[:ntrain, g], rcond=None)[0]), 1.0)
    out['trend and season, no marketing'] = trendfit
    out['straight line on total spend'] = linefit
    return out

# %%
# test scores of the model and of the baselines
testrows = {}
score = mk.score_block(panel, mu, ndev, len(weeks))
testrows['model'] = {'loss': score['loss'], 'wape': score['wape'], 'bias of the total': float(mu[ndev:].sum() / actual[ndev:].sum() - 1)}
for label, forecast in baseline_forecasts(ndev).items():
    base = mk.score_block(panel, forecast, ndev, len(weeks))
    testrows[label] = {'loss': base['loss'], 'wape': base['wape'], 'bias of the total': float(forecast[ndev:].sum() / actual[ndev:].sum() - 1)}
if 'log_search_index' in form['controls']:
    held = dict(design, controls=design['controls'].copy())
    held['controls'][ndev:, :, form['controls'].index('log_search_index')] = 0.0
    thin = rng.choice(len(mudraws), size=400, replace=False)
    post = core.posterior_arrays(idata, ['cost', 'halfspend', 'weights', 'level'] + [name for name in ['gamma', 'delta'] if name in posterior])
    heldmu = np.zeros(actual.shape)
    for k in thin:
        base, media = mk.expected_parts(panel, held, post['cost'][k], post['halfspend'][k], post['weights'][k], post['level'][k], post['gamma'][k] if 'gamma' in post else None, post['delta'][k] if 'delta' in post else None)
        heldmu = heldmu + (base + media.sum(axis=2)) / len(thin)
    heldscore = mk.score_block(panel, heldmu, ndev, len(weeks))
    testrows['model, search interest held at its usual level'] = {'loss': heldscore['loss'], 'wape': heldscore['wape'], 'bias of the total': float(heldmu[ndev:].sum() / actual[ndev:].sum() - 1)}
testtable = pd.DataFrame(testrows).T
print(testtable.round(4).to_string())
print('share of test region-weeks inside the 90 percent interval: ' + str(round(100 * float(inside[ndev:].mean()), 1)) + ' percent')
for g, region in enumerate(regions):
    print(region + ': test loss ' + str(round(score['loss by market'][g], 3)) + ', test WAPE ' + str(round(100 * score['wape by market'][g], 2)) + ' percent')
bestbase = testtable.drop(index=[name for name in testtable.index if name.startswith('model')])['loss'].idxmin()
print('test loss minus training loss (last 52 building weeks): ' + str(round(score['loss'] - fityear['loss'], 3)) + ' (gate 1.0)')
print('model beats the best baseline (' + bestbase + ') in loss and WAPE: ' + str(bool(score['loss'] < testtable.loc[bestbase, 'loss'] and score['wape'] < testtable.loc[bestbase, 'wape'])))
results['test'] = {'table': testtable.to_dict(), 'inside 90': float(inside[ndev:].mean()), 'gap to training': score['loss'] - fityear['loss'], 'loss by region': score['loss by market'], 'wape by region': score['wape by market']}

# %%
# fit on the building weeks and forecast of the test weeks by region
fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
for g, region in enumerate(regions):
    ax[g].fill_between(weeks, low[:, g], high[:, g], color='lightblue', label='90 percent interval')
    ax[g].plot(weeks, mu[:, g], color='tab:blue', linewidth=1, label='model')
    ax[g].plot(weeks, actual[:, g], color='black', linewidth=0.7, label='orders')
    ax[g].axvline(weeks[ndev], color='grey', linestyle=':')
    ax[g].set_ylabel(region, fontsize=8)
ax[0].legend(fontsize=7, ncol=3)
ax[0].set_title('Fit and test forecast')
plt.tight_layout()
fig.savefig(os.path.join(DOCSPATH, 'fit_and_test.png'), dpi=110, facecolor='#ffffff')
plt.show()

# %% [markdown]
# #### Reading
# * Test weeks: loss 1.53 and WAPE 4.27 percent, against 8.22 and 8.73 percent for the best baseline, the straight line on total spend. The total is off by 0.4 percent.
# * The test loss is 0.099 above the training loss of the last 52 building weeks: far inside the gate of 1.0.
# * 93.3 percent of the test region-weeks lie inside the 90 percent interval.
# * By region: British Columbia is the weakest (loss 1.96, WAPE 6.36 percent), Prairies and Atlantic the best (1.16).
# * What the scored weeks know: with search interest held at its usual level, as a forecast made in advance would have to, the loss is 2.44 and the WAPE 5.23 percent. Still far better than the baselines, but the measured demand is worth 0.9 of loss.
# * This is the first and only time the test weeks were scored for this version. A first version of the simulated history was scored on its own test weeks before the data were revised (see the technical document).

# %% [markdown]
# ### Production fit on all weeks
# * The same form, fitted on all 230 weeks, so that the plan year (the last 52 weeks) is inside the fitted window. Same sampler settings, with 4,500 kept draws per chain to leave room above the goal for the effective sample size.
# * The draws are saved as plain arrays, with the form of the model and its convergence table as text. All results in 04_results_and_budget come from these files.

# %%
# production fit on all weeks, its convergence, and saving
panelall, designall, modelall, specall = mk.build_form(table, form, len(weeks))
idataall = core.sample_model(modelall, 4500, 2000, 4, 2027, 0.99, False)
rowall, summaryall = convergence_row(idataall, names, 4500)
passedall = bool(rowall['largest R-hat'] <= 1.01 and rowall['smallest bulk sample size'] >= 2000 and rowall['smallest tail sample size'] >= 2000 and rowall['divergent draws'] == 0 and rowall['draws at maximum tree depth'] == 0 and rowall['smallest energy diagnostic'] > 0.3)
for key, value in rowall.items():
    print(key + ': ' + str(round(value, 4)))
print('all convergence limits of the goal met: ' + str(passedall))
keepnames = ['cost', 'halfspend', 'weights', 'level', 'decay'] + [name for name in ['gamma', 'delta', 'sigma', 'disp', 'cost_spread', 'cost_centre'] if name in idataall['posterior']]
saved = core.posterior_arrays(idataall, keepnames)
saved['mu_mean'] = core.draws_of(idataall, 'mu').mean(axis=0)
formfile = {'form': form, 'spec': specall, 'channels': channels, 'regions': regions, 'weeks': len(weeks), 'first week': str(weeks[0])[:10], 'last week': str(weeks[-1])[:10], 'chains': 4, 'draws per chain': 4500, 'blended cost': designall['blended'], 'scale': designall['scale'].tolist(), 'size': designall['size'].tolist(), 'convergence': dict(rowall, passed=passedall), 'order': 'saturation of the weekly spend first, then carry-over of the orders'}
mk.save_fit(MODELPATH, 'production_fit', saved, formfile)
results['convergence production fit'] = dict(rowall, passed=passedall)

# %%
# module check: the saved draws, loaded through the module, must give the sampler's expected orders
loaded, loadedform = mk.load_fit(MODELPATH, 'production_fit')
thin = np.arange(0, len(loaded['cost']), 60)
check = np.zeros(panelall['target'].shape)
for k in thin:
    base, media = mk.expected_parts(panelall, designall, loaded['cost'][k], loaded['halfspend'][k], loaded['weights'][k], loaded['level'][k], loaded['gamma'][k] if 'gamma' in loaded else None, loaded['delta'][k] if 'delta' in loaded else None)
    check = check + (base + media.sum(axis=2)) / len(thin)
exact = core.draws_of(idataall, 'mu')[thin].mean(axis=0)
print('largest relative difference between the module and the sampler on the same draws: ' + str(float(np.abs(check / exact - 1).max())))
print('saved arrays: ' + ', '.join([name + ' ' + str(loaded[name].shape) for name in loaded]))
results['module check'] = float(np.abs(check / exact - 1).max())
with open(os.path.join(RESULTSPATH, '03_final_model.json'), 'w') as handle:
    json.dump(results, handle, indent=1, default=float)

# %% [markdown]
# ### Summary
# * The chosen form converged in both fits: R-hat at most 1.0014, at least 2,554 effective draws, no divergent draws.
# * On the test weeks the model is off by 4.3 percent of orders against 8.7 percent for the best baseline, with no overfitting gap (0.099).
# * The data pinned down influencers and social, and said little about the average cost of search and blogs.
# * The production fit on all 230 weeks is saved as plain arrays with its form and convergence table; the module reproduces the sampler's expected orders to rounding (relative difference 3.4e-09).
# * Next: 04_results_and_budget turns the draws into business numbers, checks them against the answer key and compares budget plans.
