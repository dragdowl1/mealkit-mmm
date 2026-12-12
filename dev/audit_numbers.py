# number audit: rules as facts from the results files, key figures recomputed from the raw tables and the saved draws, and every number typed into a reading note of a notebook searched in the outputs of that notebook and in the figures derived from them
import os
import re
import sys
import json
import numpy as np
import pandas as pd
import nbformat

ROOTPATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOTPATH, 'engine'))
import mealkit_mmm as mk


# read a json file of the results folder
def load(name):
    with open(os.path.join(ROOTPATH, 'results', name)) as handle:
        return json.load(handle)


# all numbers of a text as floats, with the number of decimals each was written with
def numbers_of(text):
    found = []
    for token in re.findall(r'-?\d[\d,]*\.?\d*(?:e-?\d+)?', text):
        clean = token.replace(',', '').rstrip('.')
        if clean in ('', '-'):
            continue
        try:
            value = float(clean)
        except ValueError:
            continue
        decimals = len(clean.split('.')[1]) if '.' in clean and 'e' not in clean else 0
        found.append((value, decimals))
    return found


# true when a typed number is some output number after rounding, as it is, as a percentage, or in thousands or millions
def supported(value, decimals, outputs):
    target = abs(value)
    for scale in (1.0, 100.0, 0.001, 0.000001):
        hits = np.abs(np.round(outputs * scale, decimals) - target) < 0.5 * 10.0 ** (-decimals) + 1e-9
        if hits.any():
            return True
    return False


# figures that the reading notes derive from printed numbers instead of quoting them, computed again here from the results files and the raw data so that the notes can be checked against them
def derived_figures():
    eda = load('01_eda.json')
    exp = load('02_experiments.json')
    res = load('04_results_and_budget.json')
    plana = [name for name in res['plans']['gain expected'] if name.startswith('model plan A')][0]
    table = mk.load_table(os.path.join(ROOTPATH, 'data', 'generated', 'weekly_panel.csv'))
    weeks = np.sort(table['week'].unique())
    year = table[table['week'] >= weeks[len(weeks) - 52]]
    blogs = mk.CHANNELS.index('blogs')
    value = np.array(res['plan year']['order value'])
    tracked = np.load(os.path.join(ROOTPATH, 'data', 'truth', 'answer_key.npz'))['tracked'][len(weeks) - 52:].sum(axis=0)
    figures = {'01_eda': [eda['split']['weeks'] - eda['split']['test weeks']]}
    figures['02_experiments'] = [1.0 / (1.0 - exp['chosen form']['soften'])]
    figures['04_results_and_budget'] = [res['plan D']['budget'] - res['plan year']['spend'], res['plan D']['gain expected'] - res['plans']['gain expected'][plana], float((tracked[:, blogs] * value).sum() / mk.wide(year, 'spend_blogs').sum())]
    return figures


# numbers in the reading notes of one notebook that neither an output of the notebook nor a derived figure supports
def audit_notebook(name, derived):
    notebook = nbformat.read(os.path.join(ROOTPATH, 'notebooks', name + '.ipynb'), as_version=4)
    printed = []
    notes = []
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            for output in cell.get('outputs', []):
                if output.get('output_type') == 'stream':
                    printed.append(output['text'])
        elif cell.source.startswith('#### Reading') or cell.source.startswith('### Summary'):
            notes.append(cell.source)
    outputs = np.abs(np.array([value for value, decimals in numbers_of('\n'.join(printed))] + list(derived)))
    missing = []
    count = 0
    for note in notes:
        for line in note.split('\n'):
            for value, decimals in numbers_of(line):
                small = decimals == 0 and abs(value) < 100
                if small:
                    continue
                count = count + 1
                if not supported(value, decimals, outputs):
                    missing.append((value, line[:110]))
    return count, missing


# rules that must hold, read from the results files
def audit_rules():
    exp = load('02_experiments.json')
    fin = load('03_final_model.json')
    res = load('04_results_and_budget.json')
    plans = pd.DataFrame(res['plans'])
    plana = [name for name in plans.index if name.startswith('model plan A')][0]
    today = [name for name in plans.index if name.startswith('today')][0]
    amounts = {name: np.array(value) for name, value in res['plan amounts'].items()}
    facts = {}
    facts['gate passed, fast fit'] = bool(exp['chosen form fast fit']['gate'])
    facts['gate passed, sampler'] = bool(exp['sampler on folds']['gate'])
    facts['validation WAPE below 6 percent'] = bool(exp['chosen form fast fit']['val wape'] < 0.06)
    facts['building fit converged'] = bool(fin['convergence building fit']['passed'])
    facts['production fit converged'] = bool(fin['convergence production fit']['passed'])
    facts['test beats every baseline in loss'] = bool(all(fin['test']['table']['loss']['model'] < value for key, value in fin['test']['table']['loss'].items() if not key.startswith('model')))
    facts['test gap inside the gate'] = bool(fin['test']['gap to training'] <= 1.0)
    facts['at least 16 of 20 truths inside the ranges'] = bool(res['truth']['cells inside'] >= 16)
    facts['plan A spends the budget'] = bool(abs(amounts[plana].sum() - amounts[today].sum()) < 1.0)
    facts['plan A inside 30 percent'] = bool((amounts[plana] <= 1.3 * amounts[today] + 1).all() and (amounts[plana] >= 0.7 * amounts[today] - 1).all())
    facts['plan A gains in at least 95 percent of the draws'] = bool(plans.loc[plana, 'share of draws with a gain'] >= 0.95)
    facts['levels in order for plan A'] = bool(plans.loc[plana, 'gain certain'] <= plans.loc[plana, 'gain expected'] <= plans.loc[plana, 'gain best case'])
    facts['true gain of plan A inside its levels'] = bool(plans.loc[plana, 'gain certain'] <= plans.loc[plana, 'true gain'] <= plans.loc[plana, 'gain best case'])
    facts['all checks of the budget notebook hold'] = bool(all(res['checks'].values()))
    return facts


# key figures computed again from the raw table and the saved draws, next to the results file
def audit_recompute():
    res = load('04_results_and_budget.json')
    table = mk.load_table(os.path.join(ROOTPATH, 'data', 'generated', 'weekly_panel.csv'))
    weeks = np.sort(table['week'].unique())
    year = table[table['week'] >= weeks[len(weeks) - 52]]
    spend = float(year[['spend_' + c for c in mk.CHANNELS]].sum().sum())
    rows = [('plan year spend', spend, res['plan year']['spend']), ('plan year orders', float(year['orders'].sum()), res['plan year']['orders']), ('plan year sales', float(year['sales'].sum()), res['plan year']['sales'])]
    posterior, saved = mk.load_fit(os.path.join(ROOTPATH, 'models'), 'production_fit')
    thin = np.arange(0, len(posterior['cost']), 4)
    dollars = np.stack([mk.wide(year, 'spend_' + c) for c in mk.CHANNELS], axis=2)
    value = np.array(res['plan year']['value of an order'])
    base = mk.plan_outcome(dollars, posterior['cost'][thin], posterior['halfspend'][thin])
    plana = [name for name in res['plan amounts'] if name.startswith('model plan A')][0]
    amount = np.array(res['plan amounts'][plana])
    pattern = dollars / dollars.sum(axis=0, keepdims=True)
    plan = mk.plan_outcome(pattern * amount[None, :, :], posterior['cost'][thin], posterior['halfspend'][thin])
    gain = ((plan - base) * value[None, :, None]).sum(axis=(1, 2))
    rows.append(('plan A gain expected', float(np.median(gain)), res['plans']['gain expected'][plana]))
    rows.append(('plan A gain certain', float(np.percentile(gain, 5)), res['plans']['gain certain'][plana]))
    rows.append(('orders from ads, expected', float(np.median(base.sum(axis=(1, 2)))), res['share of orders from ads']['expected'] * res['plan year']['orders']))
    return rows


# run the three parts and print what was found
def main():
    problems = 0
    for key, passed in audit_rules().items():
        print(('ok      ' if passed else 'FAILED  ') + key)
        problems = problems + (0 if passed else 1)
    for label, again, stored in audit_recompute():
        close = abs(again - stored) <= 1e-6 * max(abs(stored), 1.0) + 0.5
        print(('ok      ' if close else 'DIFFERS ') + label + ': recomputed ' + str(round(again, 2)) + ', stored ' + str(round(stored, 2)))
        problems = problems + (0 if close else 1)
    derived = derived_figures()
    for name in ['01_eda', '02_experiments', '03_final_model', '04_results_and_budget']:
        count, missing = audit_notebook(name, derived.get(name, []))
        print(name + ': numbers in the reading notes ' + str(count) + ', not found in the outputs ' + str(len(missing)))
        for value, line in missing:
            print('   ' + str(value) + ' in: ' + line)
        problems = problems + len(missing)
    print('problems: ' + str(problems))


if __name__ == '__main__':
    main()
