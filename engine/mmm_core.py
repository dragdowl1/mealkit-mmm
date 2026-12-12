# plain building blocks of a Bayesian marketing mix model in PyMC: transformations, the model, fast and full fits, a quick convergence look, scores, separability, budget rules and reporting helpers
import warnings
import numpy as np
import pandas as pd

# the model functions need pymc and pytensor, the trace plot needs scipy and matplotlib: everything else runs on numpy and pandas alone
try:
    import pymc as pm
    import pytensor.tensor as pt
except ImportError:
    pm = None
    pt = None
try:
    from scipy import stats
    import matplotlib.pyplot as plt
except ImportError:
    stats = None
    plt = None


# normalised weights of a carry-over that falls by a constant factor, one column per entry of decay, lag 0 first
def lag_weights(decay, lmax):
    weights = np.stack([decay ** lag for lag in range(lmax + 1)])
    return weights / weights.sum(axis=0)


# carry-over weights with an immediate share and a tail that falls by a constant factor, one column per entry, lag 0 first
def tail_weights(first, decay, lmax):
    tail = np.stack([decay ** (lag - 1) for lag in range(1, lmax + 1)])
    return np.concatenate([first[None, :], (1.0 - first) * tail / tail.sum(axis=0)], axis=0)


# weighted sum of the current and the earlier periods, periods before the first one count as zero
def carry_over(values, weights):
    out = np.zeros_like(values, dtype=float)
    for lag in range(len(weights)):
        out[lag:] = out[lag:] + weights[lag] * values[:len(values) - lag]
    return out


# outcome that a spend brings in total: cost per unit of outcome at low spend, and diminishing returns around the half-saturation spend
def saturate(spend, cost, halfspend):
    return (halfspend / cost) * spend / (halfspend + spend)


# piecewise linear trend basis, one column per knot, flat after the last training period
def trend_basis(nperiods, ntrain, knots):
    position = np.minimum(np.arange(nperiods) / (ntrain - 1.0), 1.0)
    if knots == 1:
        return np.ones((nperiods, 1))
    grid = np.linspace(0.0, 1.0, knots)
    return np.maximum(0.0, 1.0 - np.abs(position[:, None] - grid[None, :]) / (grid[1] - grid[0]))


# sine and cosine columns of the yearly cycle for a list of dates
def season_basis(dates, order):
    day = pd.to_datetime(pd.Series(dates)).dt.dayofyear.to_numpy().astype(float)
    cols = []
    for k in range(1, order + 1):
        cols.append(np.sin(2.0 * np.pi * k * day / 365.25))
        cols.append(np.cos(2.0 * np.pi * k * day / 365.25))
    return np.column_stack(cols) if order > 0 else np.zeros((len(day), 0))


# training sizes of time-ordered folds: every fold trains on all periods before a cut and validates on the periods after it
def time_folds(ndev, nval, nfolds):
    return [ndev - nval * k for k in range(nfolds, 0, -1)]


# arrays of one block of periods: spend by input, its scale and the baseline drivers, with everything fitted on the training part only
def make_design(spend, ntrain, dates, driver, knots, fourier):
    design = {'spend': spend, 'ntrain': ntrain, 'scale': spend[:ntrain].max(axis=0)}
    design['trend'] = trend_basis(len(spend), ntrain, knots)
    design['season'] = season_basis(dates, fourier)
    design['driver'] = None if driver is None else driver / driver[:ntrain].mean()
    return design


# prior settings from published starting values: effect size around the blended cost, half-saturation at 0.8 of the largest period, both softened by a share
def default_prior(spend, target, ntrain, soften):
    blended = float(spend[:ntrain].sum() / target[:ntrain].sum())
    prior = {'cost_median': blended / (1.0 - soften), 'cost_sigma': 1.0, 'half_median': 0.8 * (1.0 - soften), 'half_sigma': 0.8}
    prior.update({'decay_a': 2.0, 'decay_b': 6.0, 'first_a': 3.0, 'first_b': 2.0, 'level_sigma': float(target[:ntrain].mean()), 'gamma_sigma': 0.3})
    return prior


# marketing mix model: one saturation curve per input, a carry-over, a baseline from a measured driver or a trend, and a likelihood for counts or for a continuous target
def build_model(design, target, prior, spec):
    ntrain = design['ntrain']
    nall = len(design['spend'])
    ninput = design['spend'].shape[1]
    lmax = spec['lmax']
    index = np.arange(ninput) if spec['carry_by'] == 'input' else np.zeros(ninput, dtype=int)
    ncarry = int(index.max()) + 1
    with pm.Model() as model:
        cost = pm.LogNormal('cost', np.log(prior['cost_median']), prior['cost_sigma'], shape=ninput)
        half = pm.LogNormal('half', np.log(prior['half_median']), prior['half_sigma'], shape=ninput)
        halfspend = pm.Deterministic('halfspend', half * design['scale'])
        period = (halfspend / cost) * design['spend'] / (halfspend + design['spend'])
        # carry-over: a constant factor per period, or an immediate share plus a tail
        decay = pm.Beta('decay', prior['decay_a'], prior['decay_b'], shape=ncarry)
        if spec['carry'] == 'geometric':
            weights = pt.stack([decay[index] ** lag for lag in range(lmax + 1)])
            weights = weights / weights.sum(axis=0)
        else:
            first = pm.Beta('first', prior['first_a'], prior['first_b'], shape=ncarry)
            tail = pt.stack([decay[index] ** (lag - 1) for lag in range(1, lmax + 1)])
            weights = pt.concatenate([first[index][None, :], (1.0 - first[index]) * tail / tail.sum(axis=0)], axis=0)
        weights = pm.Deterministic('weights', weights)
        padded = pt.concatenate([pt.zeros((lmax, ninput)), period], axis=0)
        media = sum(weights[lag] * padded[lmax - lag: lmax - lag + nall] for lag in range(lmax + 1))
        # baseline: a measured driver with the mean carry-over of the inputs, or a trend with an optional yearly cycle
        if spec['baseline'] == 'driver':
            level = pm.HalfNormal('level', prior['level_sigma'], shape=1)
            shared = weights.mean(axis=1)
            visits = pt.concatenate([pt.zeros(lmax), design['driver']], axis=0)
            base = level[0] * sum(shared[lag] * visits[lmax - lag: lmax - lag + nall] for lag in range(lmax + 1))
        else:
            level = pm.HalfNormal('level', prior['level_sigma'], shape=design['trend'].shape[1])
            base = pt.dot(design['trend'], level)
            if design['season'].shape[1] > 0:
                gamma = pm.Normal('gamma', 0.0, prior['gamma_sigma'], shape=design['season'].shape[1])
                base = base * pt.exp(pt.dot(design['season'], gamma))
        pm.Deterministic('base', base)
        mu = pm.Deterministic('mu', base + media.sum(axis=1))
        # likelihood: counts with extra scatter, counts on the square root with heavy tails, or a continuous target scaled by its largest training value
        if spec['likelihood'] == 'negbin':
            disp = pm.Gamma('disp', 2.0, 0.1)
            pm.NegativeBinomial('y', mu=mu[:ntrain], alpha=disp, observed=target[:ntrain])
        elif spec['likelihood'] == 'student_sqrt':
            sigma = pm.HalfNormal('sigma', 1.0)
            pm.StudentT('y', nu=4.0, mu=pt.sqrt(mu[:ntrain]), sigma=sigma, observed=np.sqrt(target[:ntrain]))
        else:
            top = float(target[:ntrain].max())
            sigma = pm.HalfNormal('sigma', 0.2)
            pm.StudentT('y', nu=4.0, mu=mu[:ntrain] / top, sigma=sigma, observed=target[:ntrain] / top)
    return model


# posterior mode of a model, the fast fit used to compare many forms on the folds
def fit_point(model):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pm.find_MAP(model=model, progressbar=False, compile_kwargs={'mode': 'FAST_COMPILE'})


# draws from the posterior of a model with the NUTS sampler
def sample_model(model, draws, tune, chains, seed, accept, keep_warmup):
    with model:
        return pm.sample(draws, tune=tune, chains=chains, cores=chains, random_seed=seed, target_accept=accept, progressbar=False, discard_tuned_samples=not keep_warmup, compute_convergence_checks=False)


# all draws of one parameter as a table: one row per draw, the chains one after the other
def draws_of(idata, name):
    values = idata['posterior'][name].to_numpy()
    return values.reshape((values.shape[0] * values.shape[1],) + values.shape[2:])


# posterior draws as plain arrays, ready to be saved with numpy and used without the sampler
def posterior_arrays(idata, names):
    return {name: draws_of(idata, name) for name in names}


# split R-hat of one parameter from its draws by chain: every chain is cut in two halves and the spread between the halves is compared with the spread inside them, for the values and for their distance from the median so that chains of different width are caught too (a plain version for a quick look, the convergence table reports the rank-normalised value of ArviZ)
def split_rhat(values):
    half = values.shape[1] // 2
    worst = 1.0
    for series in [values, np.abs(values - np.median(values))]:
        parts = np.concatenate([series[:, :half], series[:, half:2 * half]], axis=0)
        within = float(parts.var(axis=1, ddof=1).mean())
        between = float(half * parts.mean(axis=1).var(ddof=1))
        if within > 0:
            worst = max(worst, float(np.sqrt(((half - 1.0) / half * within + between / half) / within)))
    return worst


# rough effective sample size of one parameter: the number of draws divided by the sum of the autocorrelations inside the chains, cut where two neighbouring lags stop being positive
def rough_ess(values):
    nchain, ndraw = values.shape
    centred = values - values.mean(axis=1, keepdims=True)
    variance = float((centred ** 2).mean())
    if variance == 0:
        return float(nchain * ndraw)
    rho = np.array([float((centred[:, :ndraw - lag] * centred[:, lag:]).mean()) / variance for lag in range(1, ndraw // 2)])
    total = 0.0
    for k in range(0, len(rho) - 1, 2):
        if rho[k] + rho[k + 1] <= 0:
            break
        total = total + rho[k] + rho[k + 1]
    return float(nchain * ndraw / max(1.0 + 2.0 * total, 1e-9))


# quick look at a short fit: the largest split R-hat and the smallest rough effective sample size over all entries of the named parameters that the model has, and the number of divergent draws
def quick_convergence(idata, names):
    worst = 1.0
    least = np.inf
    for name in names:
        try:
            values = idata['posterior'][name].to_numpy()
        except KeyError:
            continue
        flat = values.reshape(values.shape[0], values.shape[1], -1)
        for k in range(flat.shape[2]):
            worst = max(worst, split_rhat(flat[:, :, k]))
            least = min(least, rough_ess(flat[:, :, k]))
    return {'largest split R-hat': worst, 'smallest rough effective sample size': float(least), 'divergent draws': int(idata['sample_stats']['diverging'].to_numpy().sum())}


# outcome that every input adds in every period for one set of parameters
def media_contribution(spend, cost, halfspend, weights):
    return carry_over(saturate(spend, cost, halfspend), weights)


# total outcome of every input under a spend plan, one row per posterior draw
def plan_draws(plan, cost, halfspend):
    return saturate(plan[None, :, :], cost[:, None, :], halfspend[:, None, :]).sum(axis=1)


# loss of one period: Poisson deviance of a count against its expected value
def unit_deviance(actual, expected):
    ratio = np.where(actual > 0, actual / expected, 1.0)
    return 2.0 * (actual * np.log(ratio) - (actual - expected))


# mean loss over periods
def deviance(actual, expected):
    return float(unit_deviance(actual, expected).mean())


# weighted absolute percentage error: the sum of absolute misses over the sum of actual values
def wape(actual, expected):
    return float(np.abs(actual - expected).sum() / actual.sum())


# cost per added unit of outcome of every input for every posterior draw: its spend divided by what it adds
def cost_draws(spend, cost, halfspend):
    return spend.sum(axis=0) / plan_draws(spend, cost, halfspend)


# share of posterior draws in which the row input has the lower cost than the column input
def cheaper_table(costs, names):
    return pd.DataFrame([[float((costs[:, i] < costs[:, j]).mean()) if i != j else np.nan for j in range(len(names))] for i in range(len(names))], index=names, columns=names)


# inputs of one family whose cost cannot be told apart are joined into one group
def merge_inputs(table, families):
    names = list(table.index)
    label = {c: c for c in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if families[a] == families[b] and 0.1 < table.loc[a, b] < 0.9:
                old = label[b]
                for c in names:
                    label[c] = label[a] if label[c] == old else label[c]
    return [[c for c in names if label[c] == key] for key in dict.fromkeys(label.values())]


# expected outcome of one input for a total amount spread over the periods by its pattern: the mean over the posterior draws
def input_outcome(pattern, amount, cost, halfspend):
    return float(saturate(pattern[None, :] * amount, cost[:, None], halfspend[:, None]).sum(axis=1).mean())


# outcome that the next unit of money brings on one input when its pattern over the periods is kept, one value per posterior draw
def next_unit(pattern, amount, cost, halfspend):
    periods = pattern[None, :] * amount
    return ((halfspend[:, None] ** 2 / cost[:, None]) * pattern[None, :] / (halfspend[:, None] + periods) ** 2).sum(axis=1)


# equal marginal return: split a budget in small steps, each step to the input where a unit of money adds the most expected outcome, inside a lower and an upper limit per input
def allocate_budget(patterns, budget, lower, upper, cost, halfspend, nsteps):
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    amount = lower.copy()
    ninput = len(amount)
    step = (budget - amount.sum()) / nsteps
    now = np.array([input_outcome(patterns[:, g], amount[g], cost[:, g], halfspend[:, g]) for g in range(ninput)])
    delta = np.zeros(ninput)
    more = now.copy()
    left = budget - amount.sum()
    # the loop ends when the budget is placed, or when no input has room left inside its limits
    while left > 1e-9 * max(budget, 1.0):
        for g in range(ninput):
            room = max(min(step, upper[g] - amount[g], left), 0.0)
            if abs(room - delta[g]) > 1e-12:
                delta[g] = room
                more[g] = input_outcome(patterns[:, g], amount[g] + room, cost[:, g], halfspend[:, g]) if room > 0 else now[g]
        rate = np.where(delta > 1e-12, (more - now) / np.maximum(delta, 1e-12), -np.inf)
        if not np.isfinite(rate).any():
            break
        best = int(np.argmax(rate))
        amount[best] = amount[best] + delta[best]
        left = left - delta[best]
        now[best] = more[best]
        delta[best] = 0.0
    return amount


# flexible budget: the amount of one input at which the next unit of outcome costs a target, between zero and an upper limit
def amount_for_target(pattern, target_cost, upper, cost, halfspend):
    high = float(upper)
    low = 1e-6 * high
    if 1 / float(next_unit(pattern, low, cost, halfspend).mean()) >= target_cost:
        return 0.0
    if 1 / float(next_unit(pattern, high, cost, halfspend).mean()) <= target_cost:
        return high
    for i in range(40):
        middle = 0.5 * (low + high)
        if 1 / float(next_unit(pattern, middle, cost, halfspend).mean()) < target_cost:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


# least budget for a goal: fund the inputs in small steps, each step to the input where it adds the most expected outcome, until the expected outcome reaches the goal
def budget_for_outcome(patterns, goal, lower, upper, cost, halfspend, step):
    upper = np.asarray(upper, dtype=float)
    amount = np.asarray(lower, dtype=float).copy()
    now = np.array([input_outcome(patterns[:, g], amount[g], cost[:, g], halfspend[:, g]) for g in range(len(amount))])
    more = np.array([input_outcome(patterns[:, g], amount[g] + step, cost[:, g], halfspend[:, g]) for g in range(len(amount))])
    while now.sum() < goal and bool((amount + step <= upper + 1e-9).any()):
        gain = more - now
        gain[amount + step > upper + 1e-9] = -np.inf
        best = int(np.argmax(gain))
        amount[best] = amount[best] + step
        now[best] = more[best]
        more[best] = input_outcome(patterns[:, best], amount[best] + step, cost[:, best], halfspend[:, best])
    return amount


# smallest budget that holds the outcome of a reference plan in a wanted share of the draws: the goal of the least-budget rule is raised until the share is reached
def budget_holding_outcome(patterns, base_draws, lower, upper, cost, halfspend, step, share):
    low = float(base_draws.mean())
    high = 1.5 * low
    amount = budget_for_outcome(patterns, low, lower, upper, cost, halfspend, step)
    for i in range(12):
        middle = 0.5 * (low + high)
        amount = budget_for_outcome(patterns, middle, lower, upper, cost, halfspend, step)
        held = float((plan_draws(patterns * amount[None, :], cost, halfspend).sum(axis=1) >= base_draws).mean())
        if held < share:
            low = middle
        else:
            high = middle
    return budget_for_outcome(patterns, high, lower, upper, cost, halfspend, step)


# size of the budget: for every total the split by equal marginal return with every input inside a room around its share of today (room 0 keeps the mix of today, None sets no limits), the outcome in three levels and, with a money value per unit of outcome, the profit in three levels and its difference to the plan as spent, draw by draw
def budget_sweep(patterns, totals, spent, room, seen_max, cost, halfspend, value, nsteps):
    spent = np.asarray(spent, dtype=float)
    base = plan_draws(patterns * spent[None, :], cost, halfspend).sum(axis=1)
    rows = []
    for total in totals:
        share = spent * float(total) / spent.sum()
        lower = np.zeros(len(spent)) if room is None else (1.0 - room) * share
        upper = np.full(len(spent), float(total)) if room is None else (1.0 + room) * share
        amount = share.copy() if room == 0 else allocate_budget(patterns, float(total), lower, upper, cost, halfspend, nsteps)
        plan = patterns * amount[None, :]
        outcome = plan_draws(plan, cost, halfspend).sum(axis=1)
        row = {'budget': float(amount.sum()), 'against as spent': float(amount.sum() / spent.sum()), 'outcome certain': float(np.percentile(outcome, 5)), 'outcome expected': float(np.percentile(outcome, 50)), 'outcome best case': float(np.percentile(outcome, 90)), 'average cost': float(amount.sum() / outcome.mean())}
        if seen_max is not None:
            row['inputs beyond the largest period seen'] = int((plan > np.asarray(seen_max)[None, :] * 1.0001).any(axis=0).sum())
        if value is not None:
            profit = value * outcome - amount.sum()
            gain = profit - (value * base - spent.sum())
            row.update({'profit certain': float(np.percentile(profit, 5)), 'profit expected': float(np.percentile(profit, 50)), 'profit best case': float(np.percentile(profit, 90)), 'profit of the mean': float(profit.mean())})
            row.update({'profit gain certain': float(np.percentile(gain, 5)), 'profit gain expected': float(np.percentile(gain, 50)), 'profit gain best case': float(np.percentile(gain, 90)), 'share of draws better than as spent': float((gain > 0).mean())})
        for g in range(len(amount)):
            row['amount ' + str(g)] = float(amount[g])
        rows.append(row)
    return pd.DataFrame(rows)


# share of the posterior draws in which a result lies above a level, such as a return above break-even; the draws are on the first axis, and for a cost below a level take one minus this share
def chance_above(values, level):
    return (np.asarray(values) > level).mean(axis=0)


# budgets by input under three rules of thumb: the same amount for every input, in proportion to the outcome added, in proportion to the outcome per unit of money
def thumb_amounts(budget, added, spent):
    efficiency = added / spent
    return {'same amount for every input': np.full(len(spent), budget / len(spent)), 'in proportion to outcome added': budget * added / added.sum(), 'in proportion to efficiency': budget * efficiency / efficiency.sum()}


# every strategy scored with every draw against the plan as spent: three levels of the gain, the worst draw, the money moved and the periods beyond the largest spend seen
def strategy_table(patterns, amounts, spent, seen_max, cost, halfspend):
    base = plan_draws(patterns * spent[None, :], cost, halfspend).sum(axis=1)
    rows = {}
    for name, amount in amounts.items():
        plan = patterns * np.asarray(amount, dtype=float)[None, :]
        total = plan_draws(plan, cost, halfspend).sum(axis=1)
        gain = total / base - 1
        rows[name] = {'outcome certain': float(np.percentile(total, 5)), 'outcome expected': float(np.percentile(total, 50)), 'outcome best case': float(np.percentile(total, 90)), 'gain certain': float(np.percentile(gain, 5)), 'gain expected': float(np.percentile(gain, 50)), 'gain best case': float(np.percentile(gain, 90)), 'gain of the mean': float(total.mean() / base.mean() - 1), 'worst draw': float(gain.min()), 'share of draws with a gain': float((gain > 0).mean()), 'share of the budget moved': float(np.abs(np.asarray(amount) - spent).sum() / 2 / spent.sum()), 'periods beyond the largest spend seen': int((plan > seen_max[None, :] * 1.0001).any(axis=1).sum()), 'largest period against the largest seen': float((plan / seen_max[None, :]).max())}
    return pd.DataFrame(rows).T


# expected outcome of every period for one set of saved parameters, the same arithmetic as the model: baseline plus the contribution of every input
def expected_values(design, cost, halfspend, weights, level, spec, gamma):
    media = media_contribution(design['spend'], cost, halfspend, weights).sum(axis=1)
    if spec['baseline'] == 'driver':
        return level[0] * carry_over(design['driver'], weights.mean(axis=1)) + media
    base = design['trend'].dot(level)
    if gamma is not None and design['season'].shape[1] > 0:
        base = base * np.exp(design['season'].dot(gamma))
    return base + media


# three levels of one series of draws: the level that 95 percent of the draws reach or beat, the median, and the level that only 10 percent of the draws beat
def levels_of(values, higher_is_better):
    q = np.percentile(values, [5, 50, 90] if higher_is_better else [95, 50, 10])
    return {'certain': float(q[0]), 'expected': float(q[1]), 'best case': float(q[2])}


# three levels of one measure by input: the level that 95 percent of the draws reach or beat, the median, and the level that only 10 percent of the draws beat
def confidence_levels(values, names, higher_is_better):
    q = np.percentile(values, [5, 50, 90] if higher_is_better else [95, 50, 10], axis=0)
    return pd.DataFrame({'certain': q[0], 'expected': q[1], 'best case': q[2]}, index=names)


# trace plot: one row per parameter, left the density of the draws of every chain, right the path of the draws, one colour per chain
def plot_traces(rows, path):
    shades = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    fig, ax = plt.subplots(len(rows), 2, figsize=(11, 1.45 * len(rows)), gridspec_kw={'width_ratios': [1, 2.2]}, squeeze=False)
    for i, (label, values) in enumerate(rows):
        grid = np.linspace(values.min(), values.max(), 200)
        for chain in range(values.shape[0]):
            ax[i, 0].plot(grid, stats.gaussian_kde(values[chain])(grid), color=shades[chain % 4], linewidth=1, label='chain ' + str(chain + 1))
            ax[i, 1].plot(values[chain], color=shades[chain % 4], linewidth=0.25, alpha=0.75)
        ax[i, 0].set_title(label, fontsize=9, loc='left')
        ax[i, 0].set_yticks([])
        ax[i, 0].tick_params(labelsize=8)
        ax[i, 1].tick_params(labelsize=8)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', ncol=4, fontsize=8, frameon=False)
    ax[len(rows) - 1, 0].set_xlabel('density of the draws')
    ax[len(rows) - 1, 1].set_xlabel('path of the draws, by draw')
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.25 / len(rows)))
    if path is not None:
        fig.savefig(path, dpi=110, facecolor='#ffffff')
    plt.show()
