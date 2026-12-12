# project model for the meal-kit company: the several-market model of mmm_geo with controls that scale the baseline, plus the helpers that load the weekly table and turn saved draws into results
import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmm_geo as geo
import mmm_core as core

# the model needs pymc and pytensor, everything else runs on numpy and pandas alone
try:
    import pymc as pm
    import pytensor.tensor as pt
except ImportError:
    pm = None
    pt = None

CHANNELS = ['search', 'social', 'video', 'influencer', 'blogs']
REGIONS = ['Ontario', 'Quebec', 'British Columbia', 'Prairies and Atlantic']
LABELS = {'search': 'Paid search', 'social': 'Paid social', 'video': 'Short video', 'influencer': 'Influencers', 'blogs': 'Food blogs'}


# weekly table from the csv file, sorted by week and region in the fixed order of the regions
def load_table(path):
    table = pd.read_csv(path, parse_dates=['week'])
    table['region'] = pd.Categorical(table['region'], categories=REGIONS, ordered=True)
    table = table.sort_values(['week', 'region']).reset_index(drop=True)
    table['region'] = table['region'].astype(str)
    return table


# one column of the long table as an array of periods by markets
def wide(table, column):
    return table.pivot(index='week', columns='region', values=column)[REGIONS].to_numpy(dtype=float)


# panel of the model: target, inputs by market, population, market size (1000 people unless changed) and the candidate controls as arrays
def make_panel(table, target, inputs, controls):
    panel = geo.make_panel(table, 'week', 'region', target, inputs, None)
    panel['population'] = table.groupby('region')['population'].first()[panel['markets']].to_numpy(dtype=float)
    panel['size'] = panel['population'] / 1000.0
    panel['controlnames'] = list(controls)
    panel['controls'] = np.stack([wide(table, name) for name in controls], axis=2) if len(controls) > 0 else np.zeros((len(panel['dates']), len(panel['markets']), 0))
    return panel


# design of one fold: the shared scales of mmm_geo per unit of market size, and the controls centred within each market and scaled, all from the training periods only
def make_design(panel, ntrain, knots, fourier):
    design = geo.panel_design(panel, ntrain, knots, fourier, panel['size'], 0)
    values = panel['controls']
    centre = values[:ntrain].mean(axis=0, keepdims=True)
    spread = (values[:ntrain] - centre).std(axis=(0, 1), keepdims=True)
    design['controls'] = (values - centre) / np.where(spread > 0, spread, 1.0)
    design['controlscale'] = spread[0, 0, :]
    return design


# prior settings: the published starting values of mmm_geo, softened by a share, and the width of the control effects
def make_prior(soften):
    prior = geo.geo_prior(soften)
    prior['delta_sigma'] = 0.1
    return prior


# the model: cost and half-saturation by market and input under the chosen pooling, one carry-over per input or one for all, a trend per market with a shared yearly cycle, controls that scale the baseline, a noise level per market
def build_model(panel, design, prior, spec):
    nall, nmarket, ninput = panel['spend'].shape
    lmax = spec['lmax']
    index = np.arange(ninput) if spec['carry_by'] == 'input' else np.zeros(ninput, dtype=int)
    rows = design['rows']
    cols = design['cols']
    observed = panel['target'][rows, cols]
    ncontrol = design['controls'].shape[2]
    with pm.Model() as model:
        logcost = geo.pooled_log('cost', np.log(prior['cost_ratio']), prior['cost_sigma'], prior['spread_sigma'], nmarket, ninput, spec['pool_cost'])
        loghalf = geo.pooled_log('half', np.log(prior['half_median']), prior['half_sigma'], prior['spread_sigma'], nmarket, ninput, spec['pool_half'])
        cost = pm.Deterministic('cost', design['blended'] * pt.exp(logcost))
        halfspend = pm.Deterministic('halfspend', design['scale'] * pt.exp(loghalf))
        period = (halfspend / cost)[None, :, :] * panel['spend'] / (halfspend[None, :, :] + panel['spend'])
        # carry-over: a constant factor per period, the same in every market
        decay = pm.Beta('decay', prior['decay_a'], prior['decay_b'], shape=int(index.max()) + 1)
        weights = pt.stack([decay[index] ** lag for lag in range(lmax + 1)])
        weights = pm.Deterministic('weights', weights / weights.sum(axis=0))
        padded = pt.concatenate([pt.zeros((lmax, nmarket, ninput)), period], axis=0)
        media = sum(weights[lag][None, None, :] * padded[lmax - lag: lmax - lag + nall] for lag in range(lmax + 1))
        # baseline per market: a trend with knots, a yearly cycle shared by the markets, and controls that scale it
        nknot = design['trend'].shape[1]
        level = pm.HalfNormal('level', design['level'][:, None] * np.ones((1, nknot)), shape=(nmarket, nknot))
        base = pt.dot(design['trend'], level.T)
        if design['season'].shape[1] > 0:
            gamma = pm.Normal('gamma', 0.0, prior['gamma_sigma'], shape=design['season'].shape[1])
            base = base * pt.exp(pt.dot(design['season'], gamma))[:, None]
        if ncontrol > 0:
            delta = pm.Normal('delta', 0.0, prior['delta_sigma'], shape=ncontrol)
            base = base * pt.exp(pt.dot(design['controls'], delta))
        pm.Deterministic('base', base)
        mu = pm.Deterministic('mu', base + media.sum(axis=2))
        # likelihood on the training cells, with a noise level per market
        if spec['likelihood'] == 'negbin':
            disp = pm.Gamma('disp', 2.0, 0.1, shape=nmarket)
            pm.NegativeBinomial('y', mu=mu[rows, cols], alpha=disp[cols], observed=observed)
        else:
            sigma = pm.HalfNormal('sigma', 1.0, shape=nmarket)
            pm.StudentT('y', nu=4.0, mu=pt.sqrt(mu[rows, cols]), sigma=sigma[cols], observed=np.sqrt(observed))
    return model


# expected orders of every period and market for one set of parameters, the same arithmetic as the model, returned as baseline and contribution by input
def expected_parts(panel, design, cost, halfspend, weights, level, gamma, delta):
    nmarket = panel['spend'].shape[1]
    media = np.stack([core.media_contribution(panel['spend'][:, g, :], cost[g], halfspend[g], weights) for g in range(nmarket)], axis=1)
    base = design['trend'].dot(level.T)
    if gamma is not None and design['season'].shape[1] > 0:
        base = base * np.exp(design['season'].dot(gamma))[:, None]
    if delta is not None and design['controls'].shape[2] > 0:
        base = base * np.exp(design['controls'].dot(delta))
    return base, media


# loss and metric of expected against actual orders on a block of periods, over all markets and by market
def score_block(panel, expected, first, last):
    actual = panel['target'][first:last]
    fitted = np.maximum(expected[first:last], 1e-6)
    out = {'loss': core.deviance(actual, fitted), 'wape': core.wape(actual, fitted)}
    out['loss by market'] = [core.deviance(actual[:, g], fitted[:, g]) for g in range(actual.shape[1])]
    out['wape by market'] = [core.wape(actual[:, g], fitted[:, g]) for g in range(actual.shape[1])]
    return out


# orders that every market and input adds under a plan of weekly spend, one row per posterior draw
def plan_outcome(plan, cost, halfspend):
    return geo.market_outcome(plan, cost, halfspend)


# save the draws of a fit as plain arrays and the form of the model as text
def save_fit(folder, name, posterior, form):
    np.savez_compressed(os.path.join(folder, name + '.npz'), **{key: value.astype(np.float32) for key, value in posterior.items()})
    with open(os.path.join(folder, name + '.json'), 'w') as handle:
        json.dump(form, handle, indent=1)


# load the saved draws and the form of the model
def load_fit(folder, name):
    arrays = np.load(os.path.join(folder, name + '.npz'))
    posterior = {key: arrays[key].astype(float) for key in arrays.files}
    with open(os.path.join(folder, name + '.json')) as handle:
        form = json.load(handle)
    return posterior, form


# posterior mode of a model with compiled code: the fast fit used to compare many forms on the folds
def fit_point(model):
    return pm.find_MAP(model=model, progressbar=False, compile_kwargs={'mode': 'FAST_RUN'})


# the table with the model inputs: spend, or spend at a constant price of exposure (impressions times the mean price of an impression in the training weeks)
def input_table(table, kind, ntrain):
    out = table.copy()
    weeks = np.sort(out['week'].unique())
    names = []
    for c in CHANNELS:
        if kind == 'exposure':
            train = out[out['week'] < weeks[ntrain]] if ntrain < len(weeks) else out
            out['input_' + c] = out['impressions_' + c] * train['spend_' + c].sum() / train['impressions_' + c].sum()
        else:
            out['input_' + c] = out['spend_' + c]
        names.append('input_' + c)
    return out, names


# panel, design, model and settings of a saved form, fitted on the first ntrain weeks
def build_form(table, config, ntrain):
    frame, names = input_table(table, config['inputs'], ntrain)
    panel = make_panel(frame, 'orders', names, config['controls'])
    if config['size'] == 'orders':
        panel['size'] = None
    if config['size'] == 'none':
        panel['size'] = np.ones(len(REGIONS))
    design = make_design(panel, ntrain, config['knots'], config['fourier'])
    spec = {'lmax': config['lmax'], 'carry_by': config['carry_by'], 'likelihood': config['likelihood'], 'pool_cost': config['pool_cost'], 'pool_half': config['pool_half']}
    model = build_model(panel, design, make_prior(config['soften']), spec)
    return panel, design, model, spec


# simulated orders around expected values, one set per posterior draw: the noise of the likelihood added to the model's expectation
def predictive_draws(mu, noise, likelihood, rng):
    if likelihood == 'negbin':
        shape = noise[:, None, :] * np.ones(mu.shape)
        return rng.negative_binomial(shape, shape / (shape + mu)).astype(float)
    root = np.sqrt(mu) + noise[:, None, :] * rng.standard_t(4, size=mu.shape)
    return np.maximum(root, 0.0) ** 2


# energy diagnostic of every chain: values well below 0.3 mean the sampler moves too slowly through the posterior
def energy_bfmi(energy):
    return np.square(np.diff(energy, axis=1)).mean(axis=1) / energy.var(axis=1)
