# marketing mix model for several markets in plain PyMC, built on mmm_core: a curve per market and input with a choice of pooling across markets, spend compared per unit of market size, one carry-over shared by all markets, a baseline per market
import numpy as np
import pandas as pd
import mmm_core as core

# the model needs pymc and pytensor, everything else runs on numpy and pandas alone
try:
    import pymc as pm
    import pytensor.tensor as pt
except ImportError:
    pm = None
    pt = None


# long table to arrays: periods by markets (by inputs); a cell without a row, or with a missing outcome, is marked as not seen, and a row with spend and a missing outcome still feeds the carry-over
def make_panel(table, date, market, target, inputs, driver):
    dates = np.sort(table[date].unique())
    markets = list(dict.fromkeys(table[market]))
    row = pd.Index(dates).get_indexer(table[date])
    col = table[market].map({name: k for k, name in enumerate(markets)}).to_numpy()
    outcome = table[target].to_numpy(dtype=float)
    panel = {'dates': dates, 'markets': markets, 'inputs': list(inputs), 'driver': None}
    panel['spend'] = np.zeros((len(dates), len(markets), len(inputs)))
    panel['spend'][row, col, :] = table[list(inputs)].to_numpy(dtype=float)
    panel['target'] = np.zeros((len(dates), len(markets)))
    panel['target'][row, col] = np.nan_to_num(outcome)
    panel['seen'] = np.zeros((len(dates), len(markets)), dtype=bool)
    panel['seen'][row, col] = ~np.isnan(outcome)
    if driver is not None:
        panel['driver'] = np.zeros((len(dates), len(markets)))
        panel['driver'][row, col] = table[driver].to_numpy(dtype=float)
    return panel


# the panel without the markets that have fewer than a least number of seen periods before a cut: a market joins a fold only when it has enough history in it
def keep_markets(panel, ntrain, least):
    keep = np.nonzero(panel['seen'][:ntrain].sum(axis=0) >= least)[0]
    out = dict(panel, markets=[panel['markets'][g] for g in keep], spend=panel['spend'][:, keep, :], target=panel['target'][:, keep], seen=panel['seen'][:, keep])
    out['driver'] = None if panel['driver'] is None else panel['driver'][:, keep]
    return out


# scales that make markets comparable, from the training periods only: the size of every market (given by name or in order, for example population; otherwise its mean outcome over the periods all markets share), one blended cost over all markets, and per input the largest period per unit of size; a market whose rows start inside the window with unknown earlier spend leaves its first cells out of the fit
def panel_design(panel, ntrain, knots, fourier, size, skip):
    nall = len(panel['dates'])
    train = panel['seen'] & (np.arange(nall)[:, None] < ntrain)
    for g in range(train.shape[1]):
        first = int(np.argmax(panel['seen'][:, g]))
        if first > 0 and skip > 0:
            train[first:first + skip, g] = False
    empty = [panel['markets'][g] for g in range(train.shape[1]) if not train[:, g].any()]
    if empty:
        raise ValueError('no training period before the cut for: ' + ', '.join(str(name) for name in empty) + ' (drop them with keep_markets or move the cut)')
    spend = panel['spend'] * train[:, :, None]
    target = panel['target'] * train
    level = target.sum(axis=0) / train.sum(axis=0)
    common = train.all(axis=1)
    if size is None:
        size = target[common].mean(axis=0) if common.any() else level
    elif isinstance(size, dict):
        size = np.array([size[name] for name in panel['markets']], dtype=float)
    size = np.asarray(size, dtype=float)
    design = {'ntrain': ntrain, 'train': train, 'rows': np.nonzero(train)[0], 'cols': np.nonzero(train)[1], 'level': level, 'size': size}
    design['blended'] = float(spend.sum() / target.sum())
    design['scale'] = size[:, None] * (spend / size[None, :, None]).max(axis=(0, 1))[None, :]
    design['top'] = target.max(axis=0)
    design['trend'] = core.trend_basis(nall, ntrain, knots)
    design['season'] = core.season_basis(panel['dates'], fourier)
    design['driver'] = None if panel['driver'] is None else panel['driver'] / ((panel['driver'] * train).sum(axis=0) / train.sum(axis=0))[None, :]
    return design


# prior settings for several markets: the single-market starting values as ratios to the shared scales, and the scale of the prior on the spread between markets on the log scale, with most of its mass near zero
def geo_prior(soften):
    prior = {'cost_ratio': 1.0 / (1.0 - soften), 'cost_sigma': 1.0, 'half_median': 0.8 * (1.0 - soften), 'half_sigma': 0.8, 'spread_sigma': 0.3}
    prior.update({'decay_a': 2.0, 'decay_b': 6.0, 'gamma_sigma': 0.3})
    return prior


# one parameter by market and input on the log scale; the pooling is one word for all inputs or a list with one word per input: 'full' one value for all markets, 'none' every market on its own, 'partial' every market around a shared centre with a learned spread, written with offsets so the sampler copes with few markets
def pooled_log(name, centre, sigma, spread_sigma, nmarket, ninput, pooling):
    choice = [pooling] * ninput if isinstance(pooling, str) else list(pooling)
    if len(choice) != ninput or any(word not in ('none', 'partial', 'full') for word in choice):
        raise ValueError('pooling is none, partial or full, as one word or as one word per input: ' + str(pooling))
    joint = [i for i in range(ninput) if choice[i] != 'none']
    part = [i for i in range(ninput) if choice[i] == 'partial']
    own = [i for i in range(ninput) if choice[i] == 'none']
    columns = [None] * ninput
    if joint:
        shared = pm.Normal(name + '_centre', centre, sigma, shape=len(joint))
        for k, i in enumerate(joint):
            columns[i] = shared[k] + pt.zeros(nmarket)
    if part:
        spread = pm.HalfNormal(name + '_spread', spread_sigma, shape=len(part))
        offset = pm.Normal(name + '_offset', 0.0, 1.0, shape=(nmarket, len(part)))
        for k, i in enumerate(part):
            columns[i] = columns[i] + spread[k] * offset[:, k]
    if own:
        free = pm.Normal(name + '_log', centre, sigma, shape=(nmarket, len(own)))
        for k, i in enumerate(own):
            columns[i] = free[:, k]
    return pt.stack(columns, axis=1)


# marketing mix model for several markets: cost and half-saturation by market and input under the chosen pooling, a carry-over that falls by a constant factor and is shared by the markets, a baseline and a noise level per market, fitted on the seen training cells only
def build_geo_model(panel, design, prior, spec):
    nall, nmarket, ninput = panel['spend'].shape
    lmax = spec['lmax']
    index = np.arange(ninput) if spec['carry_by'] == 'input' else np.zeros(ninput, dtype=int)
    rows = design['rows']
    cols = design['cols']
    observed = panel['target'][rows, cols]
    with pm.Model() as model:
        logcost = pooled_log('cost', np.log(prior['cost_ratio']), prior['cost_sigma'], prior['spread_sigma'], nmarket, ninput, spec['pool_cost'])
        loghalf = pooled_log('half', np.log(prior['half_median']), prior['half_sigma'], prior['spread_sigma'], nmarket, ninput, spec['pool_half'])
        cost = pm.Deterministic('cost', design['blended'] * pt.exp(logcost))
        halfspend = pm.Deterministic('halfspend', design['scale'] * pt.exp(loghalf))
        period = (halfspend / cost)[None, :, :] * panel['spend'] / (halfspend[None, :, :] + panel['spend'])
        # carry-over: a constant factor per period, the same in every market
        decay = pm.Beta('decay', prior['decay_a'], prior['decay_b'], shape=int(index.max()) + 1)
        weights = pt.stack([decay[index] ** lag for lag in range(lmax + 1)])
        weights = pm.Deterministic('weights', weights / weights.sum(axis=0))
        padded = pt.concatenate([pt.zeros((lmax, nmarket, ninput)), period], axis=0)
        media = sum(weights[lag][None, None, :] * padded[lmax - lag: lmax - lag + nall] for lag in range(lmax + 1))
        # baseline per market: a measured driver with the mean carry-over, or a trend with an optional yearly cycle shared by the markets
        if spec['baseline'] == 'driver':
            level = pm.HalfNormal('level', design['level'][:, None], shape=(nmarket, 1))
            shared = weights.mean(axis=1)
            visits = pt.concatenate([pt.zeros((lmax, nmarket)), design['driver']], axis=0)
            base = level[:, 0][None, :] * sum(shared[lag] * visits[lmax - lag: lmax - lag + nall] for lag in range(lmax + 1))
        else:
            nknot = design['trend'].shape[1]
            level = pm.HalfNormal('level', design['level'][:, None] * np.ones((1, nknot)), shape=(nmarket, nknot))
            base = pt.dot(design['trend'], level.T)
            if design['season'].shape[1] > 0:
                gamma = pm.Normal('gamma', 0.0, prior['gamma_sigma'], shape=design['season'].shape[1])
                base = base * pt.exp(pt.dot(design['season'], gamma))[:, None]
        mu = pm.Deterministic('mu', base + media.sum(axis=2))
        # likelihood on the seen training cells, with a noise level per market
        if spec['likelihood'] == 'negbin':
            disp = pm.Gamma('disp', 2.0, 0.1, shape=nmarket)
            pm.NegativeBinomial('y', mu=mu[rows, cols], alpha=disp[cols], observed=observed)
        elif spec['likelihood'] == 'student_sqrt':
            sigma = pm.HalfNormal('sigma', 1.0, shape=nmarket)
            pm.StudentT('y', nu=4.0, mu=pt.sqrt(mu[rows, cols]), sigma=sigma[cols], observed=np.sqrt(observed))
        else:
            sigma = pm.HalfNormal('sigma', 0.2, shape=nmarket)
            pm.StudentT('y', nu=4.0, mu=mu[rows, cols] / design['top'][cols], sigma=sigma[cols], observed=observed / design['top'][cols])
    return model


# expected outcome of every period and market for one set of parameters, the same arithmetic as the model
def geo_expected(panel, design, cost, halfspend, weights, level, gamma, spec):
    nall, nmarket, ninput = panel['spend'].shape
    media = np.stack([core.media_contribution(panel['spend'][:, g, :], cost[g], halfspend[g], weights).sum(axis=1) for g in range(nmarket)], axis=1)
    if spec['baseline'] == 'driver':
        return level[:, 0][None, :] * core.carry_over(design['driver'], weights.mean(axis=1)) + media
    base = design['trend'].dot(level.T)
    if gamma is not None and design['season'].shape[1] > 0:
        base = base * np.exp(design['season'].dot(gamma))[:, None]
    return base + media


# loss by market on a set of cells: the mean Poisson deviance of the seen cells of every market
def market_losses(panel, cells, expected):
    return np.array([core.deviance(panel['target'][cells[:, g], g], np.maximum(expected[cells[:, g], g], 1e-6)) for g in range(len(panel['markets']))])


# correlation between markets of what the model leaves unexplained, over the periods two markets share: values far from zero mean the markets move together for reasons the model does not hold, and the ranges are narrower than the data justify
def residual_correlation(panel, cells, expected):
    miss = np.where(cells, (panel['target'] - expected) / np.sqrt(np.maximum(expected, 1e-6)), np.nan)
    return pd.DataFrame(miss, columns=panel['markets']).corr(min_periods=8)


# outcome that every market and input adds under a spend plan (periods by markets by inputs), one row per posterior draw: summed over the markets it gives the national figure of every draw
def market_outcome(plan, cost, halfspend):
    return core.saturate(plan[None, :, :, :], cost[:, None, :, :], halfspend[:, None, :, :]).sum(axis=1)


# what pooling changes: the median and the ends of the 90 percent range of one parameter by market and input, with the width of the range relative to the median, for a fit without pooling and a fit with pooling
def shrinkage_table(alone, pooled, markets, inputs, truth):
    rows = []
    for g, market in enumerate(markets):
        for i, name in enumerate(inputs):
            a = np.percentile(alone[:, g, i], [5, 50, 95])
            b = np.percentile(pooled[:, g, i], [5, 50, 95])
            row = {'market': market, 'input': name, 'alone low': a[0], 'alone median': a[1], 'alone high': a[2], 'alone width': (a[2] - a[0]) / a[1], 'pooled low': b[0], 'pooled median': b[1], 'pooled high': b[2], 'pooled width': (b[2] - b[0]) / b[1]}
            if truth is not None:
                row.update({'truth': truth[g, i], 'alone miss': abs(np.log(a[1] / truth[g, i])), 'pooled miss': abs(np.log(b[1] / truth[g, i])), 'truth in pooled range': bool(b[0] <= truth[g, i] <= b[2])})
            rows.append(row)
    return pd.DataFrame(rows)


# markets and inputs laid side by side, so that the budget functions of mmm_core move money between markets as well as between inputs
def flatten_markets(cost, halfspend, spend, markets, inputs):
    names = [market + ': ' + name for market in markets for name in inputs]
    return cost.reshape(cost.shape[0], -1), halfspend.reshape(halfspend.shape[0], -1), spend.reshape(spend.shape[0], -1), names
