# simulator of a fictional Canadian meal-kit delivery company sized from public reports: weekly orders by region from a baseline with real external drivers and from five paid channels with diminishing returns and delayed response; the true curves are saved apart as an answer key
import os
import json
import numpy as np
import pandas as pd
import calendar_rules as cal

ROOTPATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNALPATH = os.path.join(ROOTPATH, 'data', 'external')
GENERATEDPATH = os.path.join(ROOTPATH, 'data', 'generated')
TRUTHPATH = os.path.join(ROOTPATH, 'data', 'truth')

SEED = 20261211
FIRSTWEEK = '2022-07-04'
LASTWEEK = '2026-11-23'
LMAX = 8
REGIONS = cal.REGIONS
CHANNELS = ['search', 'social', 'video', 'influencer', 'blogs']

# population by region, rounded from the Statistics Canada quarterly estimates of 2025
POPULATION = np.array([16.1e6, 9.1e6, 5.7e6, 10.3e6])

# baseline of every region (a small company, see data/business_economics.json): weekly orders per 1000 people at the start, yearly growth, the two waves of the yearly cycle (size, day of the peak) and the value of an order
BASERATE = np.array([0.0385, 0.0473, 0.0351, 0.0214])
GROWTH = np.array([0.040, 0.010, 0.060, 0.090])
SEASON = [(0.10, 40, 0.08, 75), (0.11, 35, 0.07, 78), (0.08, 45, 0.09, 72), (0.12, 30, 0.07, 75)]
BASEVALUE = np.array([96.0, 90.0, 99.0, 94.0])

# true response of every channel: cost per order at low spend, half-saturation in dollars per 1000 people and week, slope of the curve, carry-over decay, and how much the response follows the season
COSTLOW = np.array([6.4, 15.3, 17.9, 12.8, 22.3])
HALF = np.array([0.048, 0.55, 0.50, 1.50, 0.16])
SLOPE = np.array([1.0, 1.0, 1.1, 1.0, 1.0])
DECAY = np.array([0.15, 0.30, 0.40, 0.50, 0.60])
FOLLOWSEASON = np.array([0.4, 0.4, 0.0, 0.0, 0.0])

# how much dearer or cheaper an order is by region and channel (rows are regions), and how intensely each region is bought per head: the company follows the traditional rules: every region gets a budget in proportion to its sales, so regions that order more per head are bought more heavily, and the split by channel follows the last-click reports of the ad platforms, which favour search and coupon links on blogs
COSTREGION = np.array([
    [1.00, 1.05, 1.00, 1.10, 0.90],
    [1.05, 0.90, 1.15, 0.80, 1.00],
    [0.95, 0.95, 0.85, 0.90, 1.00],
    [0.85, 1.10, 1.00, 1.15, 1.30],
])
INTENSITY = np.array([
    [1.05, 1.10, 1.05, 1.00, 1.10],
    [1.10, 1.05, 1.10, 1.00, 1.15],
    [1.15, 1.10, 1.20, 1.25, 1.10],
    [0.75, 0.70, 0.75, 0.80, 0.70],
])

# typical spend of an active week in dollars per 1000 people, and the price of exposure: cost per thousand impressions and click rate
ACTIVE = np.array([0.098, 0.104, 0.070, 0.110, 0.134])
CPM = np.array([95.0, 11.0, 9.0, 22.0, 28.0])
CLICKRATE = np.array([0.060, 0.011, 0.006, 0.012, 0.020])


# weekly table of one daily series: the mean of the days of every week that starts on a Monday
def to_weekly(daily, column, weeks):
    series = daily.set_index('date')[column]
    full = series.reindex(pd.date_range(series.index.min(), weeks.max() + pd.Timedelta(days=6))).interpolate().ffill().bfill()
    weekly = full.groupby(full.index - pd.to_timedelta(full.index.dayofweek, unit='D')).mean()
    return weekly.reindex(weeks).to_numpy()


# real external series as weekly arrays: weather by region with its departure from the usual value of the season, exchange rates, oil in Canadian dollars, policy rate, unemployment, food prices
def load_external(weeks):
    weather = pd.read_csv(os.path.join(EXTERNALPATH, 'weather_daily.csv'), parse_dates=['date'])
    out = {'temperature': np.zeros((len(weeks), 4)), 'tempanomaly': np.zeros((len(weeks), 4)), 'precipitation': np.zeros((len(weeks), 4)), 'rainanomaly': np.zeros((len(weeks), 4)), 'snowfall': np.zeros((len(weeks), 4))}
    for g, region in enumerate(REGIONS):
        part = weather[weather['region'] == region].copy()
        angle = 2.0 * np.pi * part['date'].dt.dayofyear.to_numpy() / 365.25
        basis = np.column_stack([np.ones(len(part)), np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)])
        for column, name in [('temperature', 'tempanomaly'), ('precipitation', 'rainanomaly')]:
            usual = basis.dot(np.linalg.lstsq(basis, part[column].to_numpy(), rcond=None)[0])
            part[name] = part[column].to_numpy() - usual
        out['temperature'][:, g] = to_weekly(part, 'temperature', weeks)
        out['tempanomaly'][:, g] = to_weekly(part, 'tempanomaly', weeks)
        out['precipitation'][:, g] = 7.0 * to_weekly(part, 'precipitation', weeks)
        out['rainanomaly'][:, g] = 7.0 * to_weekly(part, 'rainanomaly', weeks)
        out['snowfall'][:, g] = 7.0 * to_weekly(part, 'snowfall', weeks)
    rates = pd.read_csv(os.path.join(EXTERNALPATH, 'exchange_rates_daily.csv'), parse_dates=['date'])
    oil = pd.read_csv(os.path.join(EXTERNALPATH, 'oil_wti_daily.csv'), parse_dates=['date']).dropna()
    policy = pd.read_csv(os.path.join(EXTERNALPATH, 'policy_rate_daily.csv'), parse_dates=['date'])
    jobs = pd.read_csv(os.path.join(EXTERNALPATH, 'unemployment_monthly.csv'), parse_dates=['date']).dropna()
    food = pd.read_csv(os.path.join(EXTERNALPATH, 'food_cpi_monthly.csv'), parse_dates=['date']).dropna()
    out['usdcad'] = to_weekly(rates, 'FXUSDCAD', weeks)
    out['eurcad'] = to_weekly(rates, 'FXEURCAD', weeks)
    out['oilcad'] = to_weekly(oil, 'DCOILWTICO', weeks) * out['usdcad']
    out['policyrate'] = to_weekly(policy, 'V39079', weeks)
    out['unemployment'] = to_weekly(jobs, 'LRUNTTTTCAM156S', weeks)
    out['foodcpi'] = to_weekly(food, 'foodcpi', weeks)
    return out


# series that returns to zero: every value is a share of the one before plus fresh noise, with a given long-run spread
def returning_noise(rng, nweeks, ncols, keep, spread):
    fresh = rng.normal(0.0, spread * np.sqrt(1.0 - keep ** 2), size=(nweeks, ncols))
    out = np.zeros((nweeks, ncols))
    out[0] = rng.normal(0.0, spread, size=ncols)
    for t in range(1, nweeks):
        out[t] = keep * out[t - 1] + fresh[t]
    return out


# log of the yearly cycle of the baseline by week and region
def season_log(weeks):
    day = weeks.dayofyear.to_numpy().astype(float)
    out = np.zeros((len(weeks), 4))
    for g, (first, firstpeak, second, secondpeak) in enumerate(SEASON):
        out[:, g] = first * np.cos(2.0 * np.pi * (day - firstpeak) / 365.25) + second * np.cos(4.0 * np.pi * (day - secondpeak) / 365.25)
    return out


# bursts of activity: for every region a 0 to 1 series with a few blocks per year, each with its own strength
def burst_series(rng, weeks, peryear, shortest, longest, low, high, winterpull):
    out = np.zeros((len(weeks), 4))
    quality = np.ones((len(weeks), 4))
    month = weeks.month.to_numpy()
    chance = np.where(month <= 3, 1.0 + winterpull, 1.0)
    for g in range(4):
        count = int(round(peryear * len(weeks) / 52.0))
        starts = rng.choice(len(weeks), size=count, replace=False, p=chance / chance.sum())
        for start in np.sort(starts):
            length = int(rng.integers(shortest, longest + 1))
            strength = float(rng.uniform(low, high))
            grade = float(np.exp(rng.normal(0.0, 0.12)))
            stop = min(start + length, len(weeks))
            free = out[start:stop, g] == 0.0
            out[start:stop, g] = np.where(free, strength, out[start:stop, g])
            quality[start:stop, g] = np.where(free, grade, quality[start:stop, g])
    return out, quality


# level that changes a few times per year: a step series around 1 by region
def step_levels(rng, weeks, stepweeks, low, high):
    out = np.ones((len(weeks), 4))
    for g in range(4):
        offset = int(rng.integers(0, stepweeks))
        for start in range(-offset, len(weeks), stepweeks):
            out[max(start, 0):start + stepweeks, g] = float(rng.uniform(low, high))
    return out


# spend plan of every channel as intensity relative to its typical active week, by week and region, with the quality of every flight; a few regional tests are planned in
def media_plan(rng, weeks, seasonlog, shocks, weatherlog, discount):
    nweeks = len(weeks)
    plan = np.zeros((nweeks, 4, 5))
    quality = np.ones((nweeks, 4, 5))
    years = np.arange(nweeks) / 52.18
    growth = np.exp(0.05 * years)[:, None]
    # search is always on and follows demand: more people look for meal kits, more clicks are bought; its budget cap is reset every quarter by region
    level = step_levels(rng, weeks, 13, 0.65, 1.35)
    freeze = (weeks >= pd.Timestamp('2024-09-02')) & (weeks < pd.Timestamp('2024-11-11'))
    level[freeze, 0] = level[freeze, 0] * 0.5
    level[weeks >= pd.Timestamp('2025-03-03'), 3] = level[weeks >= pd.Timestamp('2025-03-03'), 3] * 1.4
    plan[:, :, 0] = level * np.exp(0.4 * seasonlog + 0.4 * shocks + 0.3 * weatherlog) * (1.0 + 1.0 * discount) * np.exp(rng.normal(0.0, 0.10, size=(nweeks, 4)))
    quality[:, :, 0] = np.exp(returning_noise(rng, nweeks, 4, 0.8, 0.05))
    # social has a low always-on level, bursts of two or three weeks, heavy weeks during national sales and one dark period per region
    bursts, grade = burst_series(rng, weeks, 8, 2, 3, 0.7, 1.5, 0.5)
    national = (discount.min(axis=1) >= 0.07)[:, None]
    social = 0.22 * step_levels(rng, weeks, 13, 0.7, 1.3) + bursts + 0.8 * national
    for g in range(4):
        start = int(rng.integers(20, nweeks - 20))
        social[start:start + int(rng.integers(5, 8)), g] = 0.0
    plan[:, :, 1] = social
    quality[:, :, 1] = grade
    # short video runs in flights of three to five weeks, with one planned heavy flight in British Columbia
    bursts, grade = burst_series(rng, weeks, 5, 3, 5, 0.6, 1.4, 0.3)
    heavy = (weeks >= pd.Timestamp('2025-05-12')) & (weeks < pd.Timestamp('2025-06-16'))
    bursts[heavy, 2] = 2.0
    plan[:, :, 2] = bursts
    quality[:, :, 2] = grade
    # influencers are paid in short pulses of very different size
    bursts, grade = burst_series(rng, weeks, 7, 1, 2, 0.4, 2.2, 0.2)
    plan[:, :, 3] = bursts
    quality[:, :, 3] = grade
    # sponsored posts on food blogs and in newsletters are bought in blocks of four weeks
    bursts, grade = burst_series(rng, weeks, 3.5, 4, 4, 0.7, 1.3, 0.3)
    plan[:, :, 4] = bursts
    quality[:, :, 4] = grade
    return plan * growth[:, :, None] * INTENSITY[None, :, :], quality


# carry-over weights of every channel, lag 0 first: a constant decay, and for sponsored blog posts a response that peaks one week after the spend
def lag_kernels():
    lags = np.arange(LMAX + 1)[:, None]
    weights = DECAY[None, :] ** lags
    weights[:, 4] = (lags[:, 0] + 1.0) * DECAY[4] ** lags[:, 0]
    return weights / weights.sum(axis=0)


# orders per 1000 people that a spend per 1000 people brings in total, before the delay
def response(spend, costlow, half, slope):
    return (half / costlow) * spend ** slope / (half ** slope + spend ** slope)


# weighted sum of the current and the earlier weeks along the first axis
def delay(values, weights):
    out = np.zeros_like(values)
    for lag in range(len(weights)):
        out[lag:] = out[lag:] + weights[lag] * values[:len(values) - lag]
    return out


# the whole simulation: returns the weekly table for modelling, the campaign list and the answer key
def simulate():
    rng = np.random.default_rng(SEED)
    weeks = pd.date_range(FIRSTWEEK, LASTWEEK, freq='W-MON')
    nweeks = len(weeks)
    people = POPULATION / 1000.0
    external = load_external(weeks)
    years = np.arange(nweeks) / 52.18
    seasonlog = season_log(weeks)
    holidays = cal.holiday_days(weeks).to_numpy()
    breaks = cal.school_breaks(weeks).to_numpy()
    flags, eventlog = cal.event_tables(weeks)
    discount = cal.promotion_discounts(weeks, rng).to_numpy()
    shocks = returning_noise(rng, nweeks, 1, 0.5, 0.025) + returning_noise(rng, nweeks, 4, 0.3, 0.030)
    national = shocks.mean(axis=1, keepdims=True)
    # competitors promote in bursts, more often in the first months of the year; an outside tool sees it with error
    rival, unused = burst_series(rng, weeks, 5, 2, 4, 0.5, 1.0, 1.0)
    rivalseen = np.clip(rival + rng.normal(0.0, 0.10, size=rival.shape), 0.0, None)
    # own menu prices rise in steps and differ a little by region; what counts for demand is the own price against food prices in general
    steps = 0.04 * (weeks >= pd.Timestamp('2023-03-06')) + 0.03 * (weeks >= pd.Timestamp('2024-02-05')) + 0.03 * (weeks >= pd.Timestamp('2025-03-03')) + 0.02 * (weeks >= pd.Timestamp('2026-02-02'))
    pricelog = steps[:, None] + returning_noise(rng, nweeks, 4, 0.9, 0.010)
    foodlog = np.log(external['foodcpi'] / external['foodcpi'][0])[:, None]
    weatherlog = -0.006 * external['tempanomaly'] + 0.0015 * external['rainanomaly']
    macrolog = -0.02 * (external['unemployment'] - external['unemployment'].mean())[:, None]
    trendlog = GROWTH[None, :] * years[:, None]
    calendarlog = -0.05 * holidays - 0.08 * breaks
    baselog = np.log(people * BASERATE)[None, :] + trendlog + seasonlog + calendarlog + eventlog.to_numpy() + weatherlog + macrolog + 2.2 * discount - 0.07 * rival - 0.8 * (pricelog - foodlog) + shocks
    baseline = np.exp(baselog)
    # search interest in meal kits as an outside tool reports it: demand without the own promotions and without the own media
    interest = np.exp(0.9 * seasonlog + 0.5 * trendlog + 1.5 * weatherlog + macrolog + eventlog.to_numpy() + national + 0.6 * (shocks - national) + rng.normal(0.0, 0.03, size=(nweeks, 4)))
    interest = 100.0 * interest / interest.mean(axis=0, keepdims=True)
    # media: plan, price of exposure, spend and exposure
    plan, quality = media_plan(rng, weeks, seasonlog, shocks, weatherlog, discount)
    month = weeks.month.to_numpy()
    pricey = np.where(np.isin(month, [11, 12]), 1.18, np.where(month == 1, 0.92, 1.0))[:, None, None]
    pricefactor = np.ones((nweeks, 4, 5))
    pricefactor[:, :, [1, 2]] = pricey
    pricefactor = pricefactor * np.exp(rng.normal(0.0, 0.05, size=(nweeks, 4, 5)))
    spendhead = plan * ACTIVE[None, None, :]
    spend = np.round(spendhead * people[None, :, None], 0)
    spendhead = spend / people[None, :, None]
    exposure = spendhead / pricefactor
    impressions = np.round(1000.0 * spend / (CPM[None, None, :] * pricefactor * np.array([1.0, 1.0, 0.95, 1.10])[None, :, None]), 0)
    clicks = np.round(impressions * CLICKRATE[None, None, :] * np.exp(rng.normal(0.0, 0.06, size=impressions.shape)), 0)
    # response: saturate the exposure of every week, then spread the orders over the following weeks
    halfregion = HALF[None, :] * np.exp(rng.normal(0.0, 0.08, size=(4, 5)))
    costregion = COSTLOW[None, :] * COSTREGION
    modifier = quality * np.exp(FOLLOWSEASON[None, None, :] * seasonlog[:, :, None])
    immediate = response(exposure, costregion[None, :, :], halfregion[None, :, :], SLOPE[None, None, :]) * modifier * people[None, :, None]
    weights = lag_kernels()
    added = np.stack([delay(immediate[:, :, c], weights[:, c]) for c in range(5)], axis=2)
    # orders are counts drawn by source, which is the same as adding up single orders
    organic = rng.poisson(baseline)
    tracked = rng.poisson(added)
    orders = organic + tracked.sum(axis=2)
    # order value follows the own prices and discounts
    valuelog = np.log(BASEVALUE)[None, :] + 0.9 * pricelog + np.log(1.0 - 0.8 * discount) + rng.normal(0.0, 0.015, size=(nweeks, 4))
    value = np.exp(valuelog)
    sales = np.round(orders * value, 0)
    # visits and first orders: every source brings visits at its own conversion rate, and paid orders are mostly first orders
    visitrate = np.array([0.060, 0.025, 0.012, 0.020, 0.030])
    sessions = np.round((organic / 0.080 + (tracked / visitrate[None, None, :]).sum(axis=2)) * np.exp(rng.normal(0.0, 0.03, size=(nweeks, 4))), 0)
    newcustomers = rng.binomial(organic, 0.12) + rng.binomial(tracked.sum(axis=2), 0.55)
    creatives = np.where(spend > 0, 1 + rng.integers(0, 5, size=spend.shape), 0)
    # orders as the ad platforms report them on the last click: search also collects orders that came without ads or after another channel, blog links with coupon codes collect orders that were coming anyway, video and influencers lose most of theirs
    upper = tracked[:, :, 2:].sum(axis=2)
    lastclick = np.zeros(tracked.shape)
    lastclick[:, :, 0] = tracked[:, :, 0] + rng.binomial(organic, 0.06) + rng.binomial(upper, 0.25)
    lastclick[:, :, 1] = rng.binomial(tracked[:, :, 1], 0.90) + rng.binomial(organic, 0.02)
    lastclick[:, :, 2] = rng.binomial(tracked[:, :, 2], 0.35)
    lastclick[:, :, 3] = rng.binomial(tracked[:, :, 3], 0.45)
    lastclick[:, :, 4] = tracked[:, :, 4] + rng.binomial(organic, 0.03)
    rows = []
    for g, region in enumerate(REGIONS):
        part = pd.DataFrame({'week': weeks, 'region': region, 'population': POPULATION[g], 'orders': orders[:, g], 'sales': sales[:, g], 'sessions': sessions[:, g], 'new_customers': newcustomers[:, g]})
        for c, channel in enumerate(CHANNELS):
            part['spend_' + channel] = spend[:, g, c]
        for c, channel in enumerate(CHANNELS):
            part['impressions_' + channel] = impressions[:, g, c]
        for c, channel in enumerate(CHANNELS):
            part['clicks_' + channel] = clicks[:, g, c]
        for c, channel in enumerate(CHANNELS):
            part['creatives_' + channel] = creatives[:, g, c]
        for c, channel in enumerate(CHANNELS):
            part['lastclick_orders_' + channel] = lastclick[:, g, c]
        part['promo_discount'] = discount[:, g]
        part['price_index'] = np.round(100.0 * np.exp(pricelog[:, g]), 2)
        part['competitor_promo_index'] = np.round(rivalseen[:, g], 3)
        part['category_search_index'] = np.round(interest[:, g], 2)
        part['holiday_days'] = holidays[:, g]
        part['school_break'] = breaks[:, g]
        part['temperature'] = np.round(external['temperature'][:, g], 2)
        part['temperature_anomaly'] = np.round(external['tempanomaly'][:, g], 2)
        part['precipitation'] = np.round(external['precipitation'][:, g], 1)
        part['precipitation_anomaly'] = np.round(external['rainanomaly'][:, g], 1)
        part['snowfall'] = np.round(external['snowfall'][:, g], 1)
        part['food_cpi'] = np.round(external['foodcpi'], 2)
        part['usd_cad'] = np.round(external['usdcad'], 4)
        part['oil_cad'] = np.round(external['oilcad'], 2)
        part['policy_rate'] = np.round(external['policyrate'], 2)
        part['unemployment_rate'] = np.round(external['unemployment'], 2)
        part['event_severe_weather'] = flags['severe weather'].to_numpy()[:, g]
        part['event_wildfire_smoke'] = flags['wildfire smoke'].to_numpy()[:, g]
        part['event_grocery_boycott'] = flags['grocery boycott'].to_numpy()[:, g]
        part['event_sales_tax_holiday'] = flags['sales tax holiday'].to_numpy()[:, g]
        rows.append(part)
    table = pd.concat(rows, ignore_index=True)
    truth = {'weeks': weeks, 'organic': organic, 'tracked': tracked, 'baseline': baseline, 'added': added, 'immediate': immediate, 'exposure': exposure, 'modifier': modifier, 'half': halfregion, 'costlow': costregion, 'weights': weights, 'value': value, 'spend': spend, 'pricefactor': pricefactor}
    return table, truth


# list of campaigns: every unbroken run of spend of a channel in a region, with its dates, spend and number of creatives
def campaign_table(table):
    rows = []
    for region in REGIONS:
        part = table[table['region'] == region].reset_index(drop=True)
        for channel in CHANNELS:
            active = (part['spend_' + channel] > 0).to_numpy()
            block = np.cumsum(np.concatenate([[1], (active[1:] != active[:-1]).astype(int)]))
            for key in np.unique(block[active]):
                rowsin = part[(block == key) & active]
                rows.append({'region': region, 'channel': channel, 'first_week': rowsin['week'].iloc[0], 'last_week': rowsin['week'].iloc[-1], 'weeks': len(rowsin), 'spend': float(rowsin['spend_' + channel].sum()), 'impressions': float(rowsin['impressions_' + channel].sum()), 'largest_week': float(rowsin['spend_' + channel].max()), 'creatives': int(rowsin['creatives_' + channel].max())})
    out = pd.DataFrame(rows).sort_values(['first_week', 'region', 'channel']).reset_index(drop=True)
    out.insert(0, 'campaign', ['C' + str(1000 + k) for k in range(len(out))])
    return out


# write the modelling table, the campaign list and, in a folder of its own, the answer key
def main():
    os.makedirs(GENERATEDPATH, exist_ok=True)
    os.makedirs(TRUTHPATH, exist_ok=True)
    table, truth = simulate()
    table.to_csv(os.path.join(GENERATEDPATH, 'weekly_panel.csv'), index=False)
    campaign_table(table).to_csv(os.path.join(GENERATEDPATH, 'campaigns.csv'), index=False)
    arrays = {key: value for key, value in truth.items() if key != 'weeks'}
    np.savez_compressed(os.path.join(TRUTHPATH, 'answer_key.npz'), **arrays)
    settings = {'regions': REGIONS, 'channels': CHANNELS, 'population': POPULATION.tolist(), 'first_week': FIRSTWEEK, 'last_week': LASTWEEK, 'lmax': LMAX, 'slope': SLOPE.tolist(), 'decay': DECAY.tolist(), 'follow_season': FOLLOWSEASON.tolist(), 'seed': SEED, 'note': 'half and costlow in answer_key.npz are by region and channel, in dollars per 1000 people and week and in dollars per order at low spend; exposure is spend per 1000 people at a constant price of exposure'}
    with open(os.path.join(TRUTHPATH, 'settings.json'), 'w') as handle:
        json.dump(settings, handle, indent=1)
    print('weeks ' + str(table['week'].nunique()) + ', regions ' + str(table['region'].nunique()) + ', rows ' + str(len(table)) + ', columns ' + str(table.shape[1]))
    print('orders per week ' + str(int(table.groupby('week')['orders'].sum().mean())) + ', share from paid media ' + str(round(float(truth['tracked'].sum() / (truth['tracked'].sum() + truth['organic'].sum())), 3)))


if __name__ == '__main__':
    main()
