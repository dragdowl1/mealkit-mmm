# smoke test of mmm_core on generated data with a known truth: fast fit, short sampler run, separability, budget rule and the three levels
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmm_core as core


# the whole check sits in one function behind a guard: the sampler starts worker processes that import this file again
def main():
    rng = np.random.default_rng(7)
    nperiods = 156
    ntrain = 143
    names = ['search', 'social', 'video']
    families = {'search': 'online', 'social': 'online', 'video': 'broadcast'}
    true_cost = np.array([8.0, 20.0, 45.0])
    true_half = np.array([900.0, 2500.0, 4000.0])
    true_weights = core.tail_weights(np.array([0.65]), np.array([0.5]), 6)[:, 0]
    base_spend = np.array([120.0, 200.0, 150.0])
    spend = base_spend[None, :] * rng.uniform(0.6, 1.4, size=(nperiods, 3))
    for i in range(3):
        peaks = rng.choice(nperiods, size=14, replace=False)
        spend[peaks, i] = spend[peaks, i] * rng.uniform(4.0, 12.0, size=14)
    driver = 40.0 + 0.3 * np.arange(nperiods) + rng.normal(0.0, 4.0, size=nperiods)
    media = core.carry_over(core.saturate(spend, true_cost, true_half), np.tile(true_weights[:, None], (1, 3)))
    expected = 0.25 * core.carry_over(driver, true_weights) + media.sum(axis=1)
    target = rng.poisson(expected).astype(float)
    print('periods ' + str(nperiods) + ', training ' + str(ntrain) + ', inputs ' + ', '.join(names))
    print('x_train shape ' + str(spend[:ntrain].shape) + ', y_train shape ' + str(target[:ntrain].shape) + ', x_test shape ' + str(spend[ntrain:].shape) + ', y_test shape ' + str(target[ntrain:].shape))

    spec = {'lmax': 6, 'carry': 'tail', 'carry_by': 'all', 'baseline': 'driver', 'likelihood': 'student_sqrt'}
    design = core.make_design(spend, ntrain, None, driver, 2, 0)
    prior = core.default_prior(spend, target, ntrain, 0.3)
    model = core.build_model(design, target, prior, spec)
    point = core.fit_point(model)
    mu = np.maximum(point['mu'], 1e-6)
    print('fast fit: training loss ' + str(round(core.deviance(target[:ntrain], mu[:ntrain]), 3)) + ', test loss ' + str(round(core.deviance(target[ntrain:], mu[ntrain:]), 3)) + ', test WAPE ' + str(round(100 * core.wape(target[ntrain:], mu[ntrain:]), 1)) + ' percent')

    idata = core.sample_model(model, 400, 400, 2, 11, 0.9, False)
    posterior = core.posterior_arrays(idata, ['cost', 'halfspend', 'weights', 'level'])
    print('cost at low spend, median of the draws ' + str(np.round(np.median(posterior['cost'], axis=0), 1).tolist()) + ', truth ' + str(true_cost.tolist()))
    costs = core.cost_draws(spend[:ntrain], posterior['cost'], posterior['halfspend'])
    table = core.cheaper_table(costs, names)
    print('groups found: ' + str(core.merge_inputs(table, families)))
    levels = core.confidence_levels(core.plan_draws(spend[:ntrain], posterior['cost'], posterior['halfspend']), names, True)
    print(levels.round(0).to_string())

    year = spend[ntrain - 52:ntrain]
    budget = year.sum(axis=0)
    patterns = year / budget
    amount = core.allocate_budget(patterns, float(budget.sum()), 0.7 * budget, 1.3 * budget, posterior['cost'], posterior['halfspend'], 400)
    gain = core.plan_draws(patterns * amount[None, :], posterior['cost'], posterior['halfspend']).sum(axis=1) / core.plan_draws(year, posterior['cost'], posterior['halfspend']).sum(axis=1) - 1
    print('budget as spent ' + str(np.round(budget).tolist()) + ', by equal marginal return within 30 percent ' + str(np.round(amount).tolist()))
    print('gain: certain ' + str(round(100 * float(np.percentile(gain, 5)), 1)) + ', expected ' + str(round(100 * float(np.percentile(gain, 50)), 1)) + ', best case ' + str(round(100 * float(np.percentile(gain, 90)), 1)) + ' percent')
    least = core.budget_for_outcome(patterns, core.plan_draws(year, posterior['cost'], posterior['halfspend']).sum(axis=1).mean(), 0.7 * budget, 1.3 * budget, posterior['cost'], posterior['halfspend'], float(budget.sum()) / 400)
    print('least budget for the same expected outcome: ' + str(round(float(least.sum()))) + ' against ' + str(round(float(budget.sum()))))
    chains = idata['posterior']['cost'].to_numpy()
    core.plot_traces([('cost at low spend: ' + name, chains[:, :, i]) for i, name in enumerate(names)], None)
    thumbs = core.thumb_amounts(float(budget.sum()), core.plan_draws(year, posterior['cost'], posterior['halfspend']).mean(axis=0), budget)
    plans = dict({'as spent': budget, 'equal marginal return, within 30 percent': amount}, **thumbs)
    table = core.strategy_table(patterns, plans, budget, spend[:ntrain].max(axis=0), posterior['cost'], posterior['halfspend'])
    print(table[['gain certain', 'gain expected', 'gain best case', 'worst draw', 'share of the budget moved', 'periods beyond the largest spend seen']].round(3).to_string())
    held = core.budget_holding_outcome(patterns, core.plan_draws(year, posterior['cost'], posterior['halfspend']).sum(axis=1), 0.7 * budget, 1.3 * budget, posterior['cost'], posterior['halfspend'], float(budget.sum()) / 400, 0.95)
    print('budget that holds the outcome in 95 percent of the draws: ' + str(round(float(held.sum()))))
    rebuilt = core.expected_values(design, point['cost'], point['halfspend'], point['weights'], point['level'], spec, None)
    print('largest gap between the model and the plain arithmetic at the fast fit: ' + str(float(np.abs(rebuilt - point['mu']).max())))
    tight = core.allocate_budget(patterns, float(budget.sum()), 0.7 * budget, np.array([1.3, 1.001, 0.7]) * budget, posterior['cost'], posterior['halfspend'], 400)
    print('with too little room inside the limits the rule places ' + str(round(float(tight.sum()))) + ' of ' + str(round(float(budget.sum()))) + ' and stays inside every limit: ' + str(bool((tight <= np.array([1.3, 1.001, 0.7]) * budget + 1e-6).all())))
    look = core.quick_convergence(idata, ['cost', 'halfspend', 'level', 'decay', 'first'])
    print('quick look at the short fit: largest split R-hat ' + str(round(look['largest split R-hat'], 3)) + ', smallest rough effective sample size ' + str(round(look['smallest rough effective sample size'])) + ', divergent draws ' + str(look['divergent draws']))
    roas = 30.0 * core.plan_draws(year, posterior['cost'], posterior['halfspend']) / budget[None, :]
    print('chance that a unit of money comes back at a value of 30 per unit of outcome, by input: ' + str(np.round(core.chance_above(roas, 1.0), 2).tolist()))
    totals = np.linspace(0.5, 2.0, 7) * float(budget.sum())
    show = ['against as spent', 'profit certain', 'profit expected', 'profit best case', 'profit gain certain', 'profit gain expected', 'share of draws better than as spent', 'inputs beyond the largest period seen']
    for room, label in [(0, 'the mix of today kept'), (0.3, 'every input within 30 percent of its share of today')]:
        sweep = core.budget_sweep(patterns, totals, budget, room, spend[:ntrain].max(axis=0), posterior['cost'], posterior['halfspend'], 30.0, 300)
        print('size of the budget, ' + label + ':')
        print(sweep[show].round(2).to_string())
        peak = sweep.loc[sweep['profit expected'].idxmax()]
        safe = sweep[sweep['share of draws better than as spent'] >= 0.95]
        print('largest expected profit at ' + str(round(float(peak['against as spent']), 2)) + ' times the budget as spent; totals that beat the plan as spent in 95 percent of the draws: ' + str(np.round(safe['against as spent'], 2).tolist()))
        assert bool((np.diff(sweep['outcome expected']) > 0).all())
    assert look['largest split R-hat'] < 1.05 and look['smallest rough effective sample size'] > 100
    assert core.split_rhat(np.stack([np.random.default_rng(1).normal(0.0, 1.0, 500), np.random.default_rng(2).normal(0.0, 3.0, 500)])) > 1.2
    assert core.split_rhat(np.ones((2, 100))) == 1.0
    assert float(np.abs(rebuilt - point['mu']).max()) < 1e-6
    assert bool((tight <= np.array([1.3, 1.001, 0.7]) * budget + 1e-6).all())
    assert bool((amount <= 1.3 * budget + 1e-6).all()) and bool((amount >= 0.7 * budget - 1e-6).all())
    assert least.sum() <= held.sum() <= budget.sum() + 1.0
    assert abs(amount.sum() - budget.sum()) < 1.0
    assert float(np.percentile(gain, 5)) > -0.01
    assert core.wape(target[ntrain:], mu[ntrain:]) < 0.5
    print('all checks passed')


if __name__ == '__main__':
    main()
