# smoke test of mmm_geo on generated data with a known truth: three markets, one of them with few periods, fitted alone, fully pooled and partially pooled
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmm_core as core
import mmm_geo as geo


# weekly table of three markets of different size with the same media mechanism up to a small difference, the small market seen only in its last periods
def make_table(rng, nperiods, start_small):
    names = ['search', 'social', 'video']
    markets = ['large', 'middle', 'small']
    size = np.array([1.0, 0.6, 0.25])
    truth = {'cost': np.array([8.0, 20.0, 45.0])[None, :] * np.exp(rng.normal(0.0, 0.12, size=(3, 3))), 'half': np.array([900.0, 2500.0, 6000.0])[None, :] * size[:, None] * np.exp(rng.normal(0.0, 0.12, size=(3, 3)))}
    weights = core.lag_weights(np.array([0.4]), 6)[:, 0]
    dates = pd.date_range('2023-01-02', periods=nperiods, freq='W-MON')
    parts = []
    for g, market in enumerate(markets):
        spend = np.array([120.0, 200.0, 400.0])[None, :] * size[g] * rng.uniform(0.6, 1.4, size=(nperiods, 3))
        for i in range(3):
            peaks = rng.choice(nperiods, size=14, replace=False)
            spend[peaks, i] = spend[peaks, i] * rng.uniform(4.0, 12.0, size=14)
        media = core.carry_over(core.saturate(spend, truth['cost'][g], truth['half'][g]), np.tile(weights[:, None], (1, 3)))
        base = 30.0 * size[g] * (1.0 + 0.3 * np.arange(nperiods) / nperiods)
        part = pd.DataFrame(spend, columns=names)
        part['week'] = dates
        part['market'] = market
        part['customers'] = rng.poisson(base + media.sum(axis=1)).astype(float)
        parts.append(part.iloc[start_small:] if market == 'small' else part)
    return pd.concat(parts, ignore_index=True), names, markets, truth


# the whole check sits in one function behind a guard: the sampler starts worker processes that import this file again
def main():
    rng = np.random.default_rng(3)
    nperiods = 140
    ntrain = 128
    table, names, markets, truth = make_table(rng, nperiods, 104)
    panel = geo.make_panel(table, 'week', 'market', 'customers', names, None)
    # the rows of the small market start inside the window and its earlier spend is unknown: its first cells, one per lag of the carry-over, stay out of the fit
    design = geo.panel_design(panel, ntrain, 2, 0, None, 6)
    valid = panel['seen'] & (np.arange(nperiods)[:, None] >= ntrain)
    print('rows of the table ' + str(table.shape) + ', panel of spend ' + str(panel['spend'].shape) + ', training cells by market ' + str(design['train'].sum(axis=0).tolist()) + ', validation cells by market ' + str(valid.sum(axis=0).tolist()))
    print('size of the markets from the periods they share, against the largest: ' + str(np.round(design['size'] / design['size'].max(), 2).tolist()) + ', truth [1.0, 0.6, 0.25]')
    short = geo.keep_markets(panel, 100, 12)
    print('markets with at least 12 periods before a cut at period 100: ' + ', '.join(short['markets']))
    prior = geo.geo_prior(0.0)
    spec = {'lmax': 6, 'carry_by': 'all', 'baseline': 'trend', 'likelihood': 'student_sqrt', 'pool_cost': 'none', 'pool_half': 'none'}
    forms = {'no pooling': dict(spec), 'full pooling': dict(spec, pool_cost='full', pool_half='full'), 'cost partly pooled, curve shared': dict(spec, pool_cost='partial', pool_half='full')}

    # fast fit of the form without pooling: the module's arithmetic against the model
    point = core.fit_point(geo.build_geo_model(panel, design, prior, spec))
    rebuilt = geo.geo_expected(panel, design, point['cost'], point['halfspend'], point['weights'], point['level'], None, spec)
    print('largest gap between the model and the plain arithmetic at the fast fit: ' + str(float(np.abs(rebuilt - point['mu']).max())))

    # sampler for the three forms; the validation loss comes from the mean of the draws, because the fast fit is no fair judge of pooling
    draws = {}
    for label, form in forms.items():
        idata = core.sample_model(geo.build_geo_model(panel, design, prior, form), 500, 700, 2, 5, 0.95, False)
        look = core.quick_convergence(idata, ['cost', 'halfspend', 'decay', 'cost_centre', 'cost_spread', 'half_centre', 'half_spread'])
        expected = idata['posterior']['mu'].mean(('chain', 'draw')).to_numpy()
        losses = geo.market_losses(panel, valid, expected)
        print(label + ': validation loss by market ' + str(np.round(losses, 3).tolist()) + ', mean ' + str(round(float(losses.mean()), 3)) + '; largest split R-hat ' + str(round(look['largest split R-hat'], 3)) + ', smallest rough effective sample size ' + str(round(look['smallest rough effective sample size'])) + ', divergent draws ' + str(look['divergent draws']))
        draws[label] = core.posterior_arrays(idata, ['cost', 'halfspend'])
        if 'partly' in label:
            spread = core.draws_of(idata, 'cost_spread')
            print('spread of the cost between markets on the log scale, by input: median of the draws ' + str(np.round(np.median(spread, axis=0), 2).tolist()) + ', median of its prior 0.2')
            together = geo.residual_correlation(panel, design['train'], expected).to_numpy()
            print('correlation between markets of what the model leaves unexplained: ' + str(np.round(together[np.triu_indices(3, 1)], 2).tolist()))
    pooled = draws['cost partly pooled, curve shared']
    table_cost = geo.shrinkage_table(draws['no pooling']['cost'], pooled['cost'], markets, names, truth['cost'])
    print(table_cost[['market', 'input', 'alone median', 'alone width', 'pooled median', 'pooled width', 'truth', 'alone miss', 'pooled miss', 'truth in pooled range']].round(2).to_string(index=False))
    small = table_cost[table_cost['market'] == 'small']
    large = table_cost[table_cost['market'] == 'large']
    print('small market, cost at low spend: width of the 90 percent range over the median, without pooling ' + str(round(float(small['alone width'].mean()), 2)) + ', pooled ' + str(round(float(small['pooled width'].mean()), 2)) + '; miss of the median on the log scale, without pooling ' + str(round(float(small['alone miss'].mean()), 2)) + ', pooled ' + str(round(float(small['pooled miss'].mean()), 2)))
    print('large market, the same: width without pooling ' + str(round(float(large['alone width'].mean()), 2)) + ', pooled ' + str(round(float(large['pooled width'].mean()), 2)))
    print('truths inside the pooled 90 percent range: ' + str(int(table_cost['truth in pooled range'].sum())) + ' of ' + str(len(table_cost)))

    # budget over markets and inputs together on the periods all markets share, each cell within 30 percent of what it spent there
    window = np.nonzero(design['train'].all(axis=1))[0]
    year = panel['spend'][window]
    cost, half, flat, labels = geo.flatten_markets(pooled['cost'], pooled['halfspend'], year, markets, names)
    budget = flat.sum(axis=0)
    patterns = flat / budget[None, :]
    amount = core.allocate_budget(patterns, float(budget.sum()), 0.7 * budget, 1.3 * budget, cost, half, 600)
    gain = core.plan_draws(patterns * amount[None, :], cost, half).sum(axis=1) / core.plan_draws(flat, cost, half).sum(axis=1) - 1
    levels = core.levels_of(gain, True)
    print('budget by market and input over the ' + str(len(window)) + ' shared periods, as spent and by equal marginal return within 30 percent:')
    print(pd.DataFrame({'as spent': np.round(budget), 'by the rule': np.round(amount)}, index=labels).to_string())
    print('gain: certain ' + str(round(100 * levels['certain'], 1)) + ', expected ' + str(round(100 * levels['expected'], 1)) + ', best case ' + str(round(100 * levels['best case'], 1)) + ' percent')
    national = geo.market_outcome(year, pooled['cost'], pooled['halfspend']).sum(axis=1)
    print('outcome added by input over all markets, expected: ' + str(np.round(np.median(national, axis=0)).tolist()))

    assert float(np.abs(rebuilt - point['mu']).max()) < 1e-6
    assert float(small['pooled width'].mean()) < float(small['alone width'].mean())
    assert bool((amount <= 1.3 * budget + 1e-6).all()) and bool((amount >= 0.7 * budget - 1e-6).all())
    assert abs(amount.sum() - budget.sum()) < 1.0
    assert short['markets'] == ['large', 'middle']
    assert abs(float(national.sum(axis=1).mean()) - float(core.plan_draws(flat, cost, half).sum(axis=1).mean())) < 1e-6
    print('all checks passed')


if __name__ == '__main__':
    main()
