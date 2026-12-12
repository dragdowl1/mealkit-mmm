# %% [markdown]
# ### Experiments: choosing the form of the marketing mix model
# * Company: NorthPlate, a fictional Canadian meal-kit delivery company (simulated data, see 01_eda).
# * Purpose: choose the form of the model by rules stated in advance, on time-ordered folds, and hold it to an overfitting gate. The final fit is in 03_final_model.
#
# #### Goal in numbers
# * Loss: mean Poisson deviance per region-week (1 means misses as small as counting noise). Metric: WAPE, the sum of absolute misses over the sum of orders.
# * Target on the folds: validation WAPE below 6 percent, and below the best baseline in loss and WAPE.
# * Overfitting gate over all validation weeks: validation loss at most 1.0 above the training loss, WAPE at most 3 points above. It must hold for the form the rounds end with, for the fast fit and for the sampler.
# * Rule for every round: a richer part is kept when it lowers the validation loss by more than one standard error of the fold differences (the noise). A simpler part is kept unless it raises the loss by more than the noise.
# * Channels: two channels are told apart when one has the lower cost per order in at least 90 percent of the draws. Channels of one family that are not told apart are added up into one input.
# * Block tests and the genetic search do not change the form unless the search beats it by more than the noise.
# * The test weeks (the last 26) are not touched in this notebook.

# %%
import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import pymc as pm
import statsmodels.api as sm
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# %%
# paths, the project modules and fixed names
warnings.filterwarnings('ignore')
ROOTPATH = os.path.dirname(os.getcwd())
DATAPATH = os.path.join(ROOTPATH, 'data')
RESULTSPATH = os.path.join(ROOTPATH, 'results')
DOCSPATH = os.path.join(ROOTPATH, 'docs')
sys.path.insert(0, os.path.join(ROOTPATH, 'engine'))
os.environ['PYTHONPATH'] = os.path.join(ROOTPATH, 'engine')
import mmm_core as core
import mmm_geo as geo
import mealkit_mmm as mk
channels = mk.CHANNELS
regions = mk.REGIONS
ntest = 26
nval = 13
nfolds = 4
results = {}

# %% [markdown]
# ### Data, folds, loss and metric
# * Features: weekly spend of five channels by region, in dollars. Target: weekly orders by region.
# * Four time-ordered folds: each trains on all weeks before a cut and validates on the next 13 weeks. Training scores are taken on the last 52 weeks before the cut.

# %%
# load the modelling table, split off the test weeks, set the folds
table = mk.load_table(os.path.join(DATAPATH, 'model', 'model_table.csv'))
weeks = np.sort(table['week'].unique())
ndev = len(weeks) - ntest
folds = core.time_folds(ndev, nval, nfolds)
spendcols = ['spend_' + c for c in channels]
xdev = table[table['week'] < weeks[ndev]][spendcols]
ydev = table[table['week'] < weeks[ndev]]['orders']
xtest = table[table['week'] >= weeks[ndev]][spendcols]
ytest = table[table['week'] >= weeks[ndev]]['orders']
print('x_train ' + str(xdev.shape) + ', y_train ' + str(ydev.shape) + ', weeks ' + str(ndev) + ' until ' + str(weeks[ndev - 1])[:10])
print('x_test ' + str(xtest.shape) + ', y_test ' + str(ytest.shape) + ', weeks ' + str(ntest) + ' from ' + str(weeks[ndev])[:10] + ' (not used here)')
print('features: ' + ', '.join(spendcols))
print('x_train[0] ' + str(xdev.iloc[0].to_dict()) + ', y_train[0] ' + str(int(ydev.iloc[0])))
print('training weeks of the folds ' + str(folds) + ', each validates on the next ' + str(nval) + ' weeks')
with open(os.path.join(RESULTSPATH, '01_eda.json')) as handle:
    eda = json.load(handle)
edacontrols = eda['controls selected']
print('controls selected in 01_eda: ' + ', '.join(edacontrols))

# %% [markdown]
# ### Reference values for the priors
# * Published values for carry-over, saturation and effect size, with their sources (docs/published_priors.json). Kind: primary for library documentation and papers, rule of thumb for vendor notes.
# * Used here: geometric carry-over with a Beta(2, 6) prior (short memory, as published for digital channels), longest lag 8 weeks (Meridian default), half-saturation centred at 0.8 of the largest observed spend per head with a long right tail, slope fixed at 1 (Meridian), cost per order centred at the blended cost with a width of a factor of about five either way (the idea of the spend-share prior), a half-normal prior with scale 0.3 on the spread between regions (Sun et al. 2017).
# * Own choices without a published source: the Student-t likelihood with 4 degrees of freedom on the square root of orders, and the width 0.1 of the control effects on standardised controls.

# %%
# print the published reference values
with open(os.path.join(DOCSPATH, 'published_priors.json')) as handle:
    published = json.load(handle)
for row in published['references']:
    print(row['source'] + '. ' + row['parameter'] + ': ' + row['value'] + ' (' + row['kind'] + ') ' + row['url'])

# %%
# function: results of earlier runs from the cache file, so that a restart continues where it stopped
def load_cache():
    path = os.path.join(RESULTSPATH, 'cache_experiments.json')
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    return {}

# %%
# function: write the cache file
def save_cache(cache):
    with open(os.path.join(RESULTSPATH, 'cache_experiments.json'), 'w') as handle:
        json.dump(cache, handle)

# %%
# function: the table with the model inputs of one fold: spend, or spend at a constant price of exposure (impressions times the mean price of an impression in the training weeks)
def input_table(kind, ntrain):
    out = table.copy()
    names = []
    for c in channels:
        if kind == 'exposure':
            train = out[out['week'] < weeks[ntrain]]
            price = train['spend_' + c].sum() / train['impressions_' + c].sum()
            out['input_' + c] = out['impressions_' + c] * price
        else:
            out['input_' + c] = out['spend_' + c]
        names.append('input_' + c)
    return out, names

# %%
# function: panel, design and model of one form for one fold; everything fitted on data uses the training weeks only
def build_fold(config, ntrain):
    frame, names = input_table(config['inputs'], ntrain)
    panel = mk.make_panel(frame, 'orders', names, config['controls'])
    if config['size'] == 'orders':
        panel['size'] = None
    if config['size'] == 'none':
        panel['size'] = np.ones(len(regions))
    design = mk.make_design(panel, ntrain, config['knots'], config['fourier'])
    spec = {'lmax': config['lmax'], 'carry_by': config['carry_by'], 'likelihood': config['likelihood'], 'pool_cost': config['pool_cost'], 'pool_half': config['pool_half']}
    model = mk.build_model(panel, design, mk.make_prior(config['soften']), spec)
    return panel, design, model

# %%
# function: fast fit of one form on one fold, with the loss and the WAPE on the training weeks (last 52 before the cut) and on the validation weeks
def fit_fold(config, ntrain):
    panel, design, model = build_fold(config, ntrain)
    point = mk.fit_point(model)
    train = mk.score_block(panel, point['mu'], ntrain - 52, ntrain)
    val = mk.score_block(panel, point['mu'], ntrain, ntrain + nval)
    return [train['loss'], val['loss'], train['wape'], val['wape']]

# %%
# function: scores of one form on every fold, the folds fitted side by side on the four cores; results are cached
def fold_scores(config):
    key = json.dumps(config, sort_keys=True)
    if key in cache:
        return cache[key]
    rows = Parallel(n_jobs=4)(delayed(fit_fold)(config, ntrain) for ntrain in folds)
    out = {'train loss': [row[0] for row in rows], 'val loss': [row[1] for row in rows], 'train wape': [row[2] for row in rows], 'val wape': [row[3] for row in rows]}
    cache[key] = out
    save_cache(cache)
    return out

# %%
# function: one line of a round: mean scores of a form, its change against a reference with the noise of the folds, the gap to training and the gate
def score_row(scores, reference):
    change = np.array(scores['val loss']) - np.array(reference['val loss'])
    row = {'val loss': float(np.mean(scores['val loss'])), 'change': float(change.mean()), 'noise': float(change.std(ddof=1) / np.sqrt(len(change))), 'val wape': float(np.mean(scores['val wape'])), 'train loss': float(np.mean(scores['train loss'])), 'train wape': float(np.mean(scores['train wape']))}
    row['loss gap'] = row['val loss'] - row['train loss']
    row['wape gap'] = row['val wape'] - row['train wape']
    row['gate'] = bool(row['loss gap'] <= 1.0 and row['wape gap'] <= 0.03)
    return row

# %%
# function: run one round: every variant against the current form, printed as a table, and the verdict of the stated rule (richer: kept when it beats the noise, simpler: kept unless worse than the noise, block: no verdict)
def run_round(name, current, variants, kind):
    reference = fold_scores(current)
    rows = {'current form': score_row(reference, reference)}
    verdicts = {}
    for label, change in variants.items():
        config = dict(current, **change)
        rows[label] = score_row(fold_scores(config), reference)
        if kind == 'richer':
            verdicts[label] = bool(rows[label]['change'] < -rows[label]['noise'])
        else:
            verdicts[label] = bool(rows[label]['change'] <= rows[label]['noise'])
    frame = pd.DataFrame(rows).T
    print(frame[['val loss', 'change', 'noise', 'val wape', 'train loss', 'loss gap', 'wape gap', 'gate']].to_string(float_format=lambda v: str(round(v, 4))))
    if kind != 'block':
        for label in variants:
            print(label + ': ' + ('kept' if verdicts[label] else 'not kept'))
    results[name] = {'rows': frame.to_dict(), 'verdicts': verdicts}
    return frame, verdicts

# %% [markdown]
# ### Baselines on the folds
# * The mean of the last four weeks, a trend with a yearly cycle and no marketing, and a straight line on total spend, each by region.
# * Every later result is reported against the best of them.

# %%
# function: forecasts of the three baselines for one fold, as arrays of weeks by regions
def baseline_forecasts(ntrain):
    orders = mk.wide(table, 'orders')
    spend = mk.wide(table.assign(total=table[spendcols].sum(axis=1)), 'total')
    position = np.arange(len(weeks)) / ntrain
    season = core.season_basis(weeks, 2)
    basis = np.column_stack([np.ones(len(weeks)), position, season])
    out = {'mean of the last four weeks': np.tile(orders[ntrain - 4:ntrain].mean(axis=0), (len(weeks), 1))}
    trendfit = np.zeros(orders.shape)
    linefit = np.zeros(orders.shape)
    for g in range(len(regions)):
        coef = np.linalg.lstsq(basis[:ntrain], np.log(orders[:ntrain, g]), rcond=None)[0]
        trendfit[:, g] = np.exp(basis.dot(coef))
        line = np.column_stack([np.ones(len(weeks)), spend[:, g]])
        linefit[:, g] = np.maximum(line.dot(np.linalg.lstsq(line[:ntrain], orders[:ntrain, g], rcond=None)[0]), 1.0)
    out['trend and season, no marketing'] = trendfit
    out['straight line on total spend'] = linefit
    return out

# %%
# baselines on the folds
cache = load_cache()
panelplain = mk.make_panel(table, 'orders', spendcols, [])
baserows = {}
for ntrain in folds:
    for label, forecast in baseline_forecasts(ntrain).items():
        train = mk.score_block(panelplain, forecast, ntrain - 52, ntrain)
        val = mk.score_block(panelplain, forecast, ntrain, ntrain + nval)
        baserows.setdefault(label, {'train loss': [], 'val loss': [], 'train wape': [], 'val wape': []})
        for key, value in [('train loss', train['loss']), ('val loss', val['loss']), ('train wape', train['wape']), ('val wape', val['wape'])]:
            baserows[label][key].append(value)
basetable = pd.DataFrame({label: {key: float(np.mean(value)) for key, value in row.items()} for label, row in baserows.items()}).T
print(basetable.round(4).to_string())
bestbase = basetable['val loss'].idxmin()
print('best baseline: ' + bestbase + ', validation loss ' + str(round(float(basetable.loc[bestbase, 'val loss']), 3)) + ', validation WAPE ' + str(round(100 * float(basetable.loc[bestbase, 'val wape']), 1)) + ' percent')
results['baselines'] = basetable.to_dict()

# %% [markdown]
# #### Reading
# * The best baseline is the trend with a yearly cycle and no marketing: validation loss 9.06, WAPE 10.3 percent. The straight line on total spend scores 10.15 and 10.6 percent, the mean of the last four weeks 13.02 and 12.8 percent.
# * Every model below is held against 9.06 and 10.3 percent.

# %% [markdown]
# ### The model and the two ways to fit it
# * Orders of a region and week = baseline + the sum over channels of what each adds.
# * A channel: the spend of a week brings orders with diminishing returns, f(x) = (x / cost) * half / (half + x), where cost is the dollars per order at low spend and half is the weekly spend at which a dollar brings half of that. The orders are then spread over the following weeks by a carry-over that falls by a constant factor (saturation first, then carry-over).
# * Baseline per region: a trend with knots, a yearly cycle, and controls that scale it.
# * Regions: spend is compared per 1000 people, so the half-saturation is shared per head; the cost per order of a region lies around a centre shared by all regions, with a spread that is learned (partial pooling).
# * Fast fit: the posterior mode from an optimiser, seconds per fold, used to compare forms. Sampler: NUTS (Hamiltonian Monte Carlo), minutes per fit, used for everything that needs a distribution.

# %% [markdown]
# ### Round 1: the published form
# * One curve per channel and region with no sharing between regions, a carry-over per channel, a trend with three knots, two Fourier pairs, no controls, published priors.
# * Expectation from other audits: it fits well and is close to the gate or fails it.

# %%
# round 1: the published form
start = {'inputs': 'spend', 'size': 'population', 'pool_cost': 'none', 'pool_half': 'none', 'carry_by': 'input', 'lmax': 8, 'knots': 3, 'fourier': 2, 'controls': [], 'soften': 0.0, 'likelihood': 'student_sqrt'}
frame, verdicts = run_round('round 1 published form', start, {}, 'richer')
current = dict(start)

# %% [markdown]
# #### Reading
# * The published form scores a validation loss of 4.65 and a WAPE of 7.17 percent: about half the loss of the best baseline (9.06), but above the target of 6 percent.
# * The gate holds narrowly: the validation loss is 0.93 above the training loss of 3.71 (allowed 1.0).

# %% [markdown]
# ### Prior predictive check
# * Before going on: do the priors of the published form allow the data? Draws from the priors, compared with the orders of the building weeks.

# %%
# prior predictive check of the starting form on the building weeks
panel, design, model = build_fold(current, ndev)
with model:
    prior = pm.sample_prior_predictive(draws=500, var_names=['mu'], random_seed=3)
priormu = prior['prior']['mu'].to_numpy().reshape(-1, len(weeks), len(regions))[:, :ndev, :]
low = np.percentile(priormu, 5, axis=0)
high = np.percentile(priormu, 95, axis=0)
actual = panel['target'][:ndev]
inside = float(((actual >= low) & (actual <= high)).mean())
print('share of region-weeks inside the 90 percent prior band: ' + str(round(100 * inside, 1)) + ' percent')
print('orders per region-week: data median ' + str(int(np.median(actual))) + ', prior median ' + str(int(np.median(priormu))) + ', prior 5th and 95th percentile ' + str(int(np.percentile(priormu, 5))) + ' and ' + str(int(np.percentile(priormu, 95))))
fig, ax = plt.subplots(2, 2, figsize=(11, 5), sharex=True)
for g, region in enumerate(regions):
    axis = ax[g // 2, g % 2]
    axis.fill_between(weeks[:ndev], low[:, g], high[:, g], color='lightgrey', label='90 percent of prior draws')
    axis.plot(weeks[:ndev], actual[:, g], color='black', linewidth=0.8, label='orders')
    axis.set_ylabel(region, fontsize=8)
ax[0, 0].legend(fontsize=7)
fig.suptitle('Prior predictive check')
plt.tight_layout()
plt.show()
results['prior predictive'] = {'inside 90 percent band': inside}

# %% [markdown]
# #### Reading
# * 96.1 percent of the region-weeks lie inside the 90 percent prior band: the priors are wide enough for the data.
# * The prior median of 818 orders per region-week has the order of magnitude of the data median of 482. The band from 262 to 2452 is wide but not absurd.

# %% [markdown]
# ### Round 2: scaling across regions
# * The saturation curve can only be shared between regions when spend means the same thing in each. Three scalers for the size of a region: population (spend per 1000 people), the mean orders of the region, and no scaling (dollars).
# * The half-saturation is shared across regions in all three, so that the scaler matters. Rule: the scaler with the lowest validation loss is taken; equal within noise, population (a measure from outside the data).

# %%
# round 2: scalers, with the half-saturation shared across regions
current = dict(current, pool_half='full')
frame, verdicts = run_round('round 2 scaling', current, {'size by mean orders': {'size': 'orders'}, 'no scaling': {'size': 'none'}, 'no sharing of the curve (round 1)': {'pool_half': 'none'}}, 'richer')
bestsize = 'population'
for label, size in [('size by mean orders', 'orders'), ('no scaling', 'none')]:
    if verdicts[label] and frame.loc[label, 'val loss'] < frame.loc['current form', 'val loss']:
        bestsize = size
current = dict(current, size=bestsize)
if verdicts['no sharing of the curve (round 1)']:
    current = dict(current, pool_half='none')
print('scaler taken: ' + current['size'] + ', half-saturation pooling: ' + current['pool_half'])

# %% [markdown]
# #### Reading
# * The three scalers are close: population 4.64, mean orders 4.65 (worse by 0.012, noise 0.022), no scaling 4.69 (worse by 0.051, noise 0.023). Population is taken, a measure from outside the data.
# * Sharing the curve across regions scores as well as round 1 without sharing (difference 0.010, noise 0.057), so the shared curve stays. It removes 15 parameters.

# %% [markdown]
# ### Round 3: controls
# * The controls that 01_eda selected are added one at a time, in the order of their relation to the leftover found there. A control is kept when it lowers the validation loss by more than the noise.
# * Controls are chosen for what they are (calendar, price, demand, weather), and the folds decide whether each helps the forecast.

# %%
# round 3: forward test of the controls, one at a time
keptcontrols = []
controlrows = {}
for name in edacontrols:
    frame, verdicts = run_round('round 3 control ' + name, dict(current, controls=keptcontrols), {'add ' + name: {'controls': keptcontrols + [name]}}, 'richer')
    controlrows[name] = dict(frame.loc['add ' + name])
    if verdicts['add ' + name]:
        keptcontrols = keptcontrols + [name]
current = dict(current, controls=keptcontrols)
print('controls kept: ' + ', '.join(keptcontrols))
print('controls not kept: ' + ', '.join([name for name in edacontrols if name not in keptcontrols]))
results['controls kept'] = keptcontrols

# %% [markdown]
# #### Reading
# * Five of the nine controls are kept: promotion discount (loss -1.21, noise 0.60), competitor promotions (-0.41, 0.07), search interest (-0.47, 0.25), holidays (-0.38, 0.34) and school breaks (-0.23, 0.12).
# * Not kept: the rain anomaly (-0.15 with a noise of 0.20, an improvement inside the noise), the temperature anomaly (+0.013), the exchange rate (+0.020) and temperature (+0.022). 01_eda had flagged the exchange rate as related to the trend.
# * A close call by the rule: holidays (0.3825 against 0.3448).
# * With the controls the validation loss falls from 4.64 to 1.94 and the WAPE from 7.2 to 4.65 percent; the gap to training falls from 0.93 to 0.44.

# %% [markdown]
# ### Round 4: simpler parts
# * One part at a time: no yearly cycle, one or two trend knots, one carry-over shared by all channels, a shorter window. A simpler part is kept unless it raises the validation loss by more than the noise.
# * Then richer parts: four Fourier pairs, five knots, a window of 12 weeks. Kept only when they beat the noise.

# %%
# round 4a: simpler parts, applied one after the other
for label, change in [('no yearly cycle', {'fourier': 0}), ('one trend knot', {'knots': 1}), ('two trend knots', {'knots': 2}), ('one shared carry-over', {'carry_by': 'all'}), ('window of 4 weeks', {'lmax': 4})]:
    if label == 'two trend knots' and current['knots'] == 1:
        continue
    frame, verdicts = run_round('round 4 ' + label, current, {label: change}, 'simpler')
    if verdicts[label]:
        current = dict(current, **change)
print('form after the simpler parts: ' + json.dumps({key: current[key] for key in ['fourier', 'knots', 'carry_by', 'lmax']}))

# %%
# round 4b: richer parts
richer = {'four Fourier pairs': {'fourier': 4}, 'five trend knots': {'knots': 5}, 'window of 12 weeks': {'lmax': 12}}
frame, verdicts = run_round('round 4 richer parts', current, richer, 'richer')
for label, change in richer.items():
    if verdicts[label]:
        current = dict(current, **change)
print('form after round 4: ' + json.dumps({key: current[key] for key in ['fourier', 'knots', 'carry_by', 'lmax']}))

# %% [markdown]
# #### Reading
# * The yearly cycle stays: without it the loss rises by 0.351 (noise 0.109). One trend knot is too stiff (+0.932, and the gate fails with a gap of 1.04). Two knots are a little better than three (-0.058, noise 0.048) and are kept; the call is close.
# * One carry-over shared by all channels raises the loss by 0.116 (noise 0.076): not kept, every channel keeps its own carry-over. A window of 4 weeks raises it by 0.048 (noise 0.040): not kept, also close.
# * Four Fourier pairs lower the loss by 0.063 (noise 0.047) and are kept, as the AIC in 01_eda had suggested. Five knots (+0.112) and a window of 12 weeks (+0.002) are not.
# * Form after the round: four Fourier pairs, two trend knots, a carry-over per channel over 8 weeks.

# %% [markdown]
# ### Round 5: the media unit
# * Spend in dollars against spend at a constant price of exposure (impressions times the mean price of an impression in the training weeks). 01_eda showed that social and video impressions cost more in the fourth quarter.
# * Rule: the exposure input is kept when it beats the noise. Budget advice needs dollars, so spend is the simpler input.

# %%
# round 5: spend against exposure at a constant price
frame, verdicts = run_round('round 5 media unit', current, {'exposure at a constant price': {'inputs': 'exposure'}}, 'richer')
if verdicts['exposure at a constant price']:
    current = dict(current, inputs='exposure')
print('input taken: ' + current['inputs'])

# %% [markdown]
# #### Reading
# * Exposure at a constant price lowers the loss by 0.029 with a noise of 0.0325: inside the noise, so spend in dollars stays the input. The call is close; budget advice needs dollars in any case.

# %% [markdown]
# ### Round 6: softer priors
# * Expect less from marketing than the published centre: the cost centre is divided by (1 - s) and the half-saturation centre multiplied by (1 - s), so the prior expects a dearer order and earlier saturation.
# * Rule, fixed before looking: of s = 0.1, 0.2, 0.3 and 0.5 take the largest whose validation loss stays within the noise of the unsoftened form.

# %%
# round 6: softening
softer = {'soften 0.1': {'soften': 0.1}, 'soften 0.2': {'soften': 0.2}, 'soften 0.3': {'soften': 0.3}, 'soften 0.5': {'soften': 0.5}}
frame, verdicts = run_round('round 6 softening', current, softer, 'simpler')
chosen = 0.0
for label, change in softer.items():
    if verdicts[label]:
        chosen = change['soften']
current = dict(current, soften=chosen)
print('softening taken: ' + str(chosen))

# %% [markdown]
# #### Reading
# * Every softening lowers the loss by a little more than its noise (0.5: -0.014, noise 0.005); none raises it. By the rule the largest amount, 0.5, is taken at this point; the search in round 10 looks at this choice again.
# * The forecast hardly reacts to the prior centres. What softening does to the answer is measured with the sampler in 04_results_and_budget, where the model is fitted again without it.

# %% [markdown]
# ### Round 7: the likelihood
# * Student-t on the square root of orders (robust to record weeks) against the negative binomial (counts with extra scatter). Rule: the negative binomial is the standard count model and is taken when it beats the noise.

# %%
# round 7: likelihood
frame, verdicts = run_round('round 7 likelihood', current, {'negative binomial': {'likelihood': 'negbin'}}, 'richer')
if verdicts['negative binomial']:
    current = dict(current, likelihood='negbin')
print('likelihood taken: ' + current['likelihood'])

# %% [markdown]
# #### Reading
# * The negative binomial raises the loss by 0.053 with a noise of 0.055. The Student-t on the square root of orders stays.

# %%
# function: short sampler run of one form on one fold, scored with the mean over the draws; returns the scores, a quick convergence look and, when asked, the loss and WAPE of single draws by iteration with the warm-up
def fold_sampler(config, ntrain, tune, draws, seed, curves):
    key = 'sampler ' + json.dumps(config, sort_keys=True) + ' ' + str([ntrain, tune, draws, seed, curves])
    if key in cache:
        return cache[key]
    panel, design, model = build_fold(config, ntrain)
    idata = core.sample_model(model, draws, tune, 4, seed, 0.9, curves)
    mu = core.draws_of(idata, 'mu').mean(axis=0)
    train = mk.score_block(panel, mu, ntrain - 52, ntrain)
    val = mk.score_block(panel, mu, ntrain, ntrain + nval)
    out = {'train loss': train['loss'], 'val loss': val['loss'], 'train wape': train['wape'], 'val wape': val['wape'], 'val loss by market': val['loss by market']}
    out['convergence'] = core.quick_convergence(idata, ['cost', 'halfspend', 'decay', 'level', 'gamma', 'delta', 'sigma', 'disp', 'cost_centre', 'cost_spread'])
    if 'cost_spread' in idata['posterior']:
        out['spread median'] = [float(v) for v in np.median(core.draws_of(idata, 'cost_spread'), axis=0)]
    if curves:
        path = np.concatenate([idata['warmup_posterior']['mu'].to_numpy(), idata['posterior']['mu'].to_numpy()], axis=1)
        steps = list(range(0, path.shape[1], 10))
        out['steps'] = steps
        out['curve train loss'] = [float(np.mean([mk.score_block(panel, path[chain, step], ntrain - 52, ntrain)['loss'] for chain in range(4)])) for step in steps]
        out['curve val loss'] = [float(np.mean([mk.score_block(panel, path[chain, step], ntrain, ntrain + nval)['loss'] for chain in range(4)])) for step in steps]
        out['curve train wape'] = [float(np.mean([mk.score_block(panel, path[chain, step], ntrain - 52, ntrain)['wape'] for chain in range(4)])) for step in steps]
        out['curve val wape'] = [float(np.mean([mk.score_block(panel, path[chain, step], ntrain, ntrain + nval)['wape'] for chain in range(4)])) for step in steps]
    cache[key] = out
    save_cache(cache)
    return out

# %% [markdown]
# ### Round 8: sharing between regions
# * Cost per order by region: every region on its own (no pooling), around a shared centre with a learned spread (partial pooling), or one value for all regions (full pooling).
# * The fast fit is not a fair judge here: the mode of a partially pooled model sits near full pooling whatever the data say. The three are compared with short sampler runs on the folds (400 warm-up and 300 draws in 4 chains), each with a quick convergence look.
# * Rule, stated before the run: partial pooling is the published form for several markets (Sun et al. 2017) and the question is asked by region, so it is the form in place. No pooling or full pooling replaces it only when it lowers the validation loss by more than the noise.

# %%
# round 8: pooling choices with short sampler runs on the folds
poolrows = {}
poolscores = {}
for label in ['partial', 'none', 'full']:
    runs = [fold_sampler(dict(current, pool_cost=label), ntrain, 400, 300, 11, False) for ntrain in folds]
    poolscores[label] = {key: [run[key] for run in runs] for key in ['train loss', 'val loss', 'train wape', 'val wape']}
    poolrows[label] = {'largest split R-hat': max(run['convergence']['largest split R-hat'] for run in runs), 'smallest effective sample size': min(run['convergence']['smallest rough effective sample size'] for run in runs), 'divergent draws': sum(run['convergence']['divergent draws'] for run in runs), 'worst region loss': float(np.max(np.mean([run['val loss by market'] for run in runs], axis=0)))}
    if label == 'partial':
        spreads = np.mean([run['spread median'] for run in runs], axis=0)
poolframe = pd.DataFrame({label: dict(score_row(poolscores[label], poolscores['partial']), **poolrows[label]) for label in poolscores}).T
print(poolframe[['val loss', 'change', 'noise', 'val wape', 'train loss', 'loss gap', 'gate', 'worst region loss', 'largest split R-hat', 'smallest effective sample size', 'divergent draws']].to_string(float_format=lambda v: str(round(v, 4))))
print('posterior median of the spread between regions by channel: ' + ', '.join([channels[i] + ' ' + str(round(float(spreads[i]), 2)) for i in range(len(channels))]) + ' (prior median 0.20)')
pooling = 'partial'
for label in ['none', 'full']:
    if poolframe.loc[label, 'change'] < -poolframe.loc[label, 'noise'] and poolframe.loc[label, 'val loss'] < poolframe.loc[pooling, 'val loss']:
        pooling = label
current = dict(current, pool_cost=pooling)
print('pooling taken: ' + pooling)
results['round 8 pooling'] = {'rows': poolframe.to_dict(), 'spread medians': [float(v) for v in spreads], 'taken': pooling}

# %% [markdown]
# #### Reading
# * Partial pooling 1.802, no pooling 1.808 (worse by 0.006, noise 0.019), full pooling 1.775 (better by 0.027, noise 0.107). Neither beats partial pooling by more than the noise, so it stays by the stated rule. The folds do not prefer it: the three forecast equally well.
# * The quick convergence look matters here. No pooling converged (split R-hat 1.018, no divergent draws). Partial pooling did not in these short runs (split R-hat 1.10, 53 divergent draws), and full pooling failed outright (split R-hat 2.60, 302 divergent draws), so its score cannot be trusted.
# * The final fit has to show with a longer run and smaller steps that the partially pooled form converges. If it does not, the form has to change.
# * The spread between regions sits near its prior median of 0.20 for every channel (search 0.15, social 0.18, video 0.16, influencers 0.28, blogs 0.14): the amount of pooling is assumed more than learned.

# %% [markdown]
# ### Round 9: which channels can be told apart
# * Collinearity checks cannot answer this; the posterior can. The current form is sampled on all building weeks (1000 warm-up, 1000 draws, 4 chains).
# * For every pair of channels: the share of draws in which one has the lower cost per order over the last 52 building weeks, nationally and in every region. A pair is told apart at 90 percent or more (or 10 percent or less).
# * Families: social and short video (social platforms), influencers and food blogs (content partners), search on its own. Members of one family that are not told apart nationally are added up into one input.

# %%
# round 9: sample the current form on the building weeks and compare the cost per order of the channels
key = 'separability ' + json.dumps(current, sort_keys=True)
if key not in cache:
    panel, design, model = build_fold(current, ndev)
    idata = core.sample_model(model, 1000, 1000, 4, 21, 0.95, False)
    posterior = core.posterior_arrays(idata, ['cost', 'halfspend'])
    year = panel['spend'][ndev - 52:ndev]
    added = mk.plan_outcome(year, posterior['cost'], posterior['halfspend'])
    cache[key] = {'convergence': core.quick_convergence(idata, ['cost', 'halfspend', 'decay', 'level', 'gamma', 'delta', 'sigma', 'disp', 'cost_centre', 'cost_spread']), 'added': added.tolist(), 'spend': year.sum(axis=0).tolist()}
    save_cache(cache)
sep = cache[key]
added = np.array(sep['added'])
yearspend = np.array(sep['spend'])
print('convergence of this fit: ' + str(sep['convergence']))
nationalcost = yearspend.sum(axis=0)[None, :] / added.sum(axis=1)
cheaper = core.cheaper_table(nationalcost, channels)
print('share of draws in which the row channel has the lower cost per order than the column channel, national')
print(cheaper.round(3).to_string())
pairs = [(a, b) for i, a in enumerate(channels) for b in channels[i + 1:]]
apart = [pair for pair in pairs if cheaper.loc[pair[0], pair[1]] >= 0.9 or cheaper.loc[pair[0], pair[1]] <= 0.1]
print('pairs told apart nationally: ' + str(len(apart)) + ' of ' + str(len(pairs)))
families = {'search': 'search', 'social': 'social platforms', 'video': 'social platforms', 'influencer': 'content partners', 'blogs': 'content partners'}
groups = core.merge_inputs(cheaper, families)
print('inputs after the rule: ' + str(groups))
regionapart = {}
for g, region in enumerate(regions):
    regioncost = yearspend[g][None, :] / added[:, g, :]
    regiontable = core.cheaper_table(regioncost, channels)
    regionapart[region] = int(sum(1 for a, b in pairs if regiontable.loc[a, b] >= 0.9 or regiontable.loc[a, b] <= 0.1))
    print(region + ': pairs told apart ' + str(regionapart[region]) + ' of ' + str(len(pairs)))
sameapart = {}
for i, c in enumerate(channels):
    regioncosts = yearspend[:, i][None, :] / added[:, :, i]
    regiontable = core.cheaper_table(regioncosts, regions)
    count = int(sum(1 for a in range(4) for b in range(a + 1, 4) if regiontable.iloc[a, b] >= 0.9 or regiontable.iloc[a, b] <= 0.1))
    sameapart[c] = count
    print(c + ': pairs of regions told apart ' + str(count) + ' of 6')
results['round 9 separability'] = {'national': cheaper.to_dict(), 'pairs apart': len(apart), 'groups': groups, 'by region': regionapart, 'regions apart by channel': sameapart, 'convergence': sep['convergence']}

# %% [markdown]
# #### Reading
# * The fit is good enough for this question: split R-hat 1.010, 574 rough effective draws at the least, 7 divergent draws.
# * 8 of 10 pairs of channels are told apart nationally. Influencers have the lowest cost per order (lower than search in 98.7 percent of the draws and than every other channel in all draws). Blogs have the highest (search is cheaper in 93.1 percent of the draws, the others in all).
# * Not told apart: search against social (search has the lower cost in 11.5 percent of the draws, just short of the rule) and search against video (27.4 percent). Search is a family of its own, so nothing is added up and the five channels stay five inputs. What it means: the average cost of search is the least certain number, as 01_eda expected for a channel that is always on.
# * Within regions: 8 of 10 pairs in Quebec and British Columbia, 6 of 10 in Ontario and in Prairies and Atlantic.
# * Between regions, the same channel is told apart in 4 of 6 pairs of regions for influencers, 3 for social, 2 for blogs, 1 for video and none for search. Where regions are not told apart, differences between regions in the results come from how heavily each region is bought, not from a proven difference in the cost of an order.

# %% [markdown]
# ### Round 10: a small genetic search
# * The discrete choices are searched together around the built form: trend knots, Fourier pairs, window, carry-over sharing, softening, likelihood. The controls, the scaler, the pooling and the inputs are structural and stay fixed.
# * Fitness: validation loss plus the part of the gap to training that exceeds the gate. Population 6, 3 generations, no form is fitted twice.
# * Rule: the best form of the search replaces the built form only when it beats it by more than the noise.

# %%
# function: one random change of a form among the searched choices
def mutate(config, rng):
    options = {'knots': [1, 2, 3, 5], 'fourier': [0, 1, 2, 3, 4], 'lmax': [4, 6, 8, 12], 'carry_by': ['input', 'all'], 'soften': [0.0, 0.1, 0.2, 0.3, 0.5], 'likelihood': ['student_sqrt', 'negbin']}
    key = list(options)[int(rng.integers(0, len(options)))]
    choices = [value for value in options[key] if value != config[key]]
    return dict(config, **{key: choices[int(rng.integers(0, len(choices)))]})

# %%
# function: fitness of a form, lower is better: validation loss plus the excess of the gap over the gate
def fitness(config):
    scores = fold_scores(config)
    gap = float(np.mean(scores['val loss']) - np.mean(scores['train loss']))
    return float(np.mean(scores['val loss'])) + max(0.0, gap - 1.0)

# %%
# round 10: the search
rng = np.random.default_rng(5)
population = [dict(current)] + [mutate(current, rng) for k in range(5)]
seen = {}
for generation in range(3):
    for config in population:
        seen[json.dumps(config, sort_keys=True)] = fitness(config)
    ranked = sorted(population, key=fitness)
    print('generation ' + str(generation + 1) + ': best fitness ' + str(round(fitness(ranked[0]), 4)) + ', forms fitted so far ' + str(len(seen)))
    population = ranked[:3] + [mutate(ranked[int(rng.integers(0, 3))], rng) for k in range(3)]
bestkey = min(seen, key=seen.get)
bestform = json.loads(bestkey)
searchrow = score_row(fold_scores(bestform), fold_scores(current))
changed = {key: bestform[key] for key in bestform if bestform[key] != current[key]}
print('built form: fitness ' + str(round(fitness(current), 4)))
print('best form of the search: fitness ' + str(round(seen[bestkey], 4)) + ', differs in ' + str(changed))
print('change against the built form ' + str(round(searchrow['change'], 4)) + ', noise ' + str(round(searchrow['noise'], 4)))
adopt = bool(searchrow['change'] < -searchrow['noise'] and len(changed) > 0)
if adopt:
    current = dict(bestform)
print('search result adopted: ' + str(adopt))
results['round 10 search'] = {'forms': len(seen), 'best differs in': changed, 'change': searchrow['change'], 'noise': searchrow['noise'], 'adopted': adopt}

# %% [markdown]
# #### Reading
# * The search fitted 12 forms. Its best form differs from the built form in one part: softening 0.3 instead of 0.5.
# * It lowers the validation loss by 0.0056 with a noise of 0.0014. That beats the noise, so by the rule it is adopted. The difference is tiny against a loss of 1.80: the folds do not really tell the two apart, and the rule decides.
# * With 0.3 the prior expects an order to cost 1.43 times the blended cost and saturation at 0.56 of the largest weekly spend per head.

# %% [markdown]
# ### The chosen form and the overfitting gate, fast fit
# * The form the rounds end with, its scores on the folds against the best baseline, and the gate over all validation weeks.

# %%
# the chosen form against the goal, fast fit
final = fold_scores(current)
finalrow = score_row(final, final)
print('chosen form: ' + json.dumps(current))
print('validation loss ' + str(round(finalrow['val loss'], 3)) + ' (best baseline ' + str(round(float(basetable.loc[bestbase, 'val loss']), 3)) + '), validation WAPE ' + str(round(100 * finalrow['val wape'], 2)) + ' percent (best baseline ' + str(round(100 * float(basetable.loc[bestbase, 'val wape']), 2)) + ')')
print('training loss ' + str(round(finalrow['train loss'], 3)) + ', training WAPE ' + str(round(100 * finalrow['train wape'], 2)) + ' percent')
print('gap: loss ' + str(round(finalrow['loss gap'], 3)) + ' (gate 1.0), WAPE ' + str(round(100 * finalrow['wape gap'], 2)) + ' points (gate 3.0)')
print('gate passed: ' + str(finalrow['gate']) + ', target WAPE below 6 percent met: ' + str(bool(finalrow['val wape'] < 0.06)) + ', better than the best baseline: ' + str(bool(finalrow['val loss'] < basetable.loc[bestbase, 'val loss'] and finalrow['val wape'] < basetable.loc[bestbase, 'val wape'])))
print('by fold: validation loss ' + str([round(v, 3) for v in final['val loss']]) + ', training loss ' + str([round(v, 3) for v in final['train loss']]))
results['chosen form'] = current
results['chosen form fast fit'] = finalrow

# %% [markdown]
# #### Reading
# * The chosen form: spend per 1000 people, the cost per order partly pooled across regions, one saturation curve per channel shared by the regions, a carry-over per channel over 8 weeks, two trend knots, four Fourier pairs, five controls, priors softened by 0.3, Student-t on the square root of orders.
# * Validation loss 1.80 against 9.06 for the best baseline, validation WAPE 4.49 percent against 10.27: the forecast is off by 4.5 percent of the order volume. The target of 6 percent is met.
# * The gate holds over all validation weeks: the validation loss is 0.325 above the training loss (allowed 1.0), the WAPE 0.57 points above (allowed 3.0).
# * By fold the validation loss is 2.14, 1.91, 1.35 and 1.81: the first fold is the weakest.

# %% [markdown]
# ### Block tests
# * One part of the chosen form is taken away or changed back at a time. Stated beforehand: block tests do not change the form. They show what each part is worth.

# %%
# block tests on the chosen form
blocks = {}
for name in current['controls']:
    blocks['without ' + name] = {'controls': [c for c in current['controls'] if c != name]}
blocks['without all controls'] = {'controls': []}
blocks['without the yearly cycle'] = {'fourier': 0}
blocks['one carry-over for all channels'] = {'carry_by': 'all'}
blocks['one curve per region (no sharing)'] = {'pool_half': 'none', 'pool_cost': 'none'}
blocks['no scaling by population'] = {'size': 'none'}
blocks['exposure at a constant price'] = {'inputs': 'exposure'}
blocks['negative binomial'] = {'likelihood': 'negbin'}
blocks['no softening'] = {'soften': 0.0}
blocks['window of 4 weeks'] = {'lmax': 4}
blocks = {label: change for label, change in blocks.items() if any(current[key] != value for key, value in change.items())}
frame, verdicts = run_round('block tests', current, blocks, 'block')

# %% [markdown]
# #### Reading
# * Worth the most: the promotion discount (+1.55 without it), search interest (+0.97), the yearly cycle (+0.36) and competitor promotions (+0.28). School breaks and holidays are worth 0.11 each, a carry-over per channel 0.10. Without any control the loss is 4.48.
# * Equal to the chosen form within noise: one curve per region (+0.006, noise 0.024), no scaling by population (+0.016, noise 0.019), the negative binomial (+0.027, noise 0.044) and exposure at a constant price (-0.030, noise 0.039).
# * No softening scores 0.004 better (noise 0.003). The direction turned after round 8 moved the cost to partial pooling: in round 6 the loss fell with softening, now it rises a little with it (1.798 without, 1.802 at 0.3, 1.808 at 0.5). Softening 0.3 is therefore kept as the cautious assumption of the project brief (expect less from ads), not because the folds prefer it. Its effect on the answer is measured in 04_results_and_budget.
# * As stated beforehand, the form is not changed.

# %%
# function: the control selection of 01_eda repeated on the training weeks of one fold: screen by signal and collinearity, then the stepwise rule
def select_controls(ntrain):
    names = [name for name in eda['controls selected'] + eda['controls not selected'] if name in table.columns]
    frame = table[table['week'] < weeks[ntrain]]
    parts = []
    for region in regions:
        part = frame[frame['region'] == region].sort_values('week')
        position = np.arange(len(part)) / len(part)
        day = part['week'].dt.dayofyear.to_numpy().astype(float)
        head = part[spendcols].to_numpy() / (part['population'].iloc[0] / 1000)
        basis = np.column_stack([np.ones(len(part)), position, position ** 2] + [f(2.0 * np.pi * k * day / 365.25) for k in (1, 2) for f in (np.sin, np.cos)] + [np.log1p(head), np.log1p(np.roll(head, 1, axis=0))])
        values = np.log(part['orders'].to_numpy(dtype=float))
        out = pd.DataFrame({'leftover': (values - basis.dot(np.linalg.lstsq(basis, values, rcond=None)[0]))[1:]})
        for name in names:
            out[name] = (part[name].to_numpy(dtype=float) - part[name].mean())[1:]
        parts.append(out)
    screen = pd.concat(parts, ignore_index=True)
    ordered = sorted(names, key=lambda name: abs(np.corrcoef(screen[name], screen['leftover'])[0, 1]), reverse=True)
    included = []
    for name in ordered:
        included.append(name)
        fit = sm.OLS(screen['leftover'], sm.add_constant(screen[included])).fit()
        while len(included) > 0 and fit.pvalues[included].max() > 0.05:
            included.remove(fit.pvalues[included].idxmax())
            if len(included) > 0:
                fit = sm.OLS(screen['leftover'], sm.add_constant(screen[included])).fit()
    return included

# %% [markdown]
# ### Leak check
# * The controls were selected in 01_eda with all building weeks in view, which includes the validation weeks of the folds. They are selected again inside every fold from its training weeks only, restricted to the controls this notebook kept, and the fold is scored with what was found there.
# * The difference to the scores above is the amount by which the fold scores are flattered.

# %%
# leak check: controls found inside each fold
leakloss = []
for k, ntrain in enumerate(folds):
    found = [name for name in select_controls(ntrain) if name in current['controls']]
    config = dict(current, controls=[name for name in current['controls'] if name in found])
    panel, design, model = build_fold(config, ntrain)
    point = mk.fit_point(model)
    loss = mk.score_block(panel, point['mu'], ntrain, ntrain + nval)['loss']
    leakloss.append(loss)
    print('fold ' + str(k + 1) + ': controls found in the fold ' + str(len(found)) + ' of ' + str(len(current['controls'])) + ', missing ' + str([name for name in current['controls'] if name not in found]) + ', validation loss ' + str(round(loss, 3)) + ' against ' + str(round(final['val loss'][k], 3)))
flatter = float(np.mean(leakloss) - np.mean(final['val loss']))
print('validation loss with controls found inside the folds ' + str(round(float(np.mean(leakloss)), 3)) + ', flattered by ' + str(round(flatter, 3)))
results['leak check'] = {'loss inside folds': float(np.mean(leakloss)), 'flattered by': flatter}

# %% [markdown]
# #### Reading
# * The selection inside each fold finds all five controls in every fold. The fold scores are not flattered (0.000).

# %% [markdown]
# ### The sampler on the folds, with learning curves
# * The chosen form is sampled on every fold (500 warm-up, 500 draws, 4 chains) and scored with the mean over the draws. The gate has to hold here too.
# * Learning curves: the loss and the WAPE of single draws by sampler iteration, warm-up included, on the training and on the validation weeks, averaged over chains and folds. After the warm-up both lines must be flat and close to each other.
# * A single draw scores worse than the mean over draws, because averaging removes part of the error.

# %%
# sampler on the folds and learning curves
runs = [fold_sampler(current, ntrain, 500, 500, 31, True) for ntrain in folds]
samplerscores = {key: [run[key] for run in runs] for key in ['train loss', 'val loss', 'train wape', 'val wape']}
samplerrow = score_row(samplerscores, samplerscores)
print('sampler, mean over draws: validation loss ' + str(round(samplerrow['val loss'], 3)) + ', training loss ' + str(round(samplerrow['train loss'], 3)) + ', validation WAPE ' + str(round(100 * samplerrow['val wape'], 2)) + ' percent, training WAPE ' + str(round(100 * samplerrow['train wape'], 2)) + ' percent')
print('gap: loss ' + str(round(samplerrow['loss gap'], 3)) + ' (gate 1.0), WAPE ' + str(round(100 * samplerrow['wape gap'], 2)) + ' points (gate 3.0), gate passed: ' + str(samplerrow['gate']))
print('short fits: largest split R-hat ' + str(round(max(run['convergence']['largest split R-hat'] for run in runs), 3)) + ', smallest rough effective sample size ' + str(int(min(run['convergence']['smallest rough effective sample size'] for run in runs))) + ', divergent draws ' + str(sum(run['convergence']['divergent draws'] for run in runs)))
steps = np.array(runs[0]['steps'])
curves = {key: np.mean([run[key] for run in runs], axis=0) for key in ['curve train loss', 'curve val loss', 'curve train wape', 'curve val wape']}
after = steps >= 500
half = after & (steps < 750)
rest = steps >= 750
print('single draws after warm-up: training loss ' + str(round(float(curves['curve train loss'][after].mean()), 3)) + ', validation loss ' + str(round(float(curves['curve val loss'][after].mean()), 3)) + ', training WAPE ' + str(round(100 * float(curves['curve train wape'][after].mean()), 2)) + ', validation WAPE ' + str(round(100 * float(curves['curve val wape'][after].mean()), 2)))
print('validation loss, first half of the draws ' + str(round(float(curves['curve val loss'][half].mean()), 3)) + ', second half ' + str(round(float(curves['curve val loss'][rest].mean()), 3)))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(steps, curves['curve train loss'], color='tab:blue', label='training weeks')
ax[0].plot(steps, curves['curve val loss'], color='tab:orange', label='validation weeks')
ax[0].axvline(500, color='grey', linestyle=':', label='end of warm-up')
ax[0].set_yscale('log')
ax[0].set_title('Learning curves: loss')
ax[0].set_xlabel('sampler iteration')
ax[0].legend(fontsize=8)
ax[1].plot(steps, 100 * curves['curve train wape'], color='tab:blue', label='training weeks')
ax[1].plot(steps, 100 * curves['curve val wape'], color='tab:orange', label='validation weeks')
ax[1].axvline(500, color='grey', linestyle=':', label='end of warm-up')
ax[1].set_yscale('log')
ax[1].set_title('Learning curves: WAPE, percent')
ax[1].set_xlabel('sampler iteration')
ax[1].legend(fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(DOCSPATH, 'learning_curves.png'), dpi=110, facecolor='#ffffff')
plt.show()
results['sampler on folds'] = dict(samplerrow, single_draw_train_loss=float(curves['curve train loss'][after].mean()), single_draw_val_loss=float(curves['curve val loss'][after].mean()))

# %% [markdown]
# #### Reading
# * The sampler agrees with the fast fit: validation loss 1.787, training loss 1.477, validation WAPE 4.48 percent, training WAPE 3.92 percent. The gap is 0.31 in loss and 0.56 points in WAPE: the gate holds.
# * The learning curves are flat after the warm-up (validation loss 1.908 in the first half of the draws, 1.901 in the second). Single draws score 1.558 on the training weeks and 1.905 on the validation weeks.
# * The short fits are not converged enough for ranges: split R-hat up to 1.088, 60 rough effective draws at the least, 94 divergent draws over the four folds. They serve the mean forecast only. The final fit in 03_final_model runs longer with smaller steps and is held to the full convergence table.

# %%
# save the chosen form and the results of this notebook
with open(os.path.join(RESULTSPATH, '02_experiments.json'), 'w') as handle:
    json.dump(results, handle, indent=1, default=float)
print('saved the chosen form and ' + str(len(results)) + ' result blocks')

# %% [markdown]
# ### Summary
# * The chosen form beats the best baseline by a wide margin (validation loss 1.80 against 9.06, WAPE 4.5 against 10.3 percent) and passes the overfitting gate with the fast fit (gap 0.325) and with the sampler (gap 0.31).
# * What lowered the loss most: the controls, above all the promotion discount and search interest; then two trend knots and four Fourier pairs.
# * Regions: population as the scaler, one curve shape per channel, a cost per order per region around a shared centre. The three pooling choices forecast equally well; partial pooling stays by the stated rule and has to prove its convergence in the final fit.
# * Channels: 8 of 10 pairs are told apart. Search is not told apart from social and video: its average cost is the least certain number, and a test is the way to settle it.
# * Close calls and what works against the form: holidays, two trend knots, the window of 8 weeks and the exposure input were decided by small margins; softening 0.3 instead of 0.5 by a tiny one; the negative binomial, one curve per region and no scaling score as well as the chosen form; no softening scores slightly better (0.004, noise 0.003), so the softening is a deliberate cautious assumption and not a choice of the folds.
# * Next: 03_final_model fits this form with the full sampler, checks convergence and scores the test weeks once.
