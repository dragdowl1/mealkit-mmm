# calendar of public holidays, school breaks, real outside events and own price promotions for the four regions
import numpy as np
import pandas as pd

REGIONS = ['Ontario', 'Quebec', 'British Columbia', 'Prairies and Atlantic']


# date of Easter Sunday of a year by the anonymous Gregorian rule
def easter_sunday(year):
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month = (h + m - 7 * n + 114) // 31
    day = (h + m - 7 * n + 114) % 31 + 1
    return pd.Timestamp(year=year, month=month, day=day)


# date of the n-th given weekday of a month, Monday is 0
def nth_weekday(year, month, weekday, n):
    first = pd.Timestamp(year=year, month=month, day=1)
    shift = (weekday - first.dayofweek) % 7
    return first + pd.Timedelta(days=shift + 7 * (n - 1))


# statutory holidays of one year as rows of date, name and the regions that observe it
def holidays_of_year(year):
    everyone = REGIONS
    notquebec = ['Ontario', 'British Columbia', 'Prairies and Atlantic']
    victoria = pd.Timestamp(year=year, month=5, day=24)
    victoria = victoria - pd.Timedelta(days=(victoria.dayofweek - 0) % 7)
    rows = [
        (pd.Timestamp(year=year, month=1, day=1), 'New Year', everyone),
        (nth_weekday(year, 2, 0, 3), 'Family Day', notquebec),
        (easter_sunday(year) - pd.Timedelta(days=2), 'Good Friday', everyone),
        (victoria, 'Victoria Day', everyone),
        (pd.Timestamp(year=year, month=6, day=24), 'Saint-Jean-Baptiste', ['Quebec']),
        (pd.Timestamp(year=year, month=7, day=1), 'Canada Day', everyone),
        (nth_weekday(year, 8, 0, 1), 'Civic Holiday', notquebec),
        (nth_weekday(year, 9, 0, 1), 'Labour Day', everyone),
        (pd.Timestamp(year=year, month=9, day=30), 'Truth and Reconciliation', ['British Columbia']),
        (nth_weekday(year, 10, 0, 2), 'Thanksgiving', everyone),
        (pd.Timestamp(year=year, month=11, day=11), 'Remembrance Day', ['British Columbia', 'Prairies and Atlantic']),
        (pd.Timestamp(year=year, month=12, day=25), 'Christmas', everyone),
        (pd.Timestamp(year=year, month=12, day=26), 'Boxing Day', everyone),
    ]
    return rows


# number of statutory holiday days per week and region
def holiday_days(weeks):
    table = pd.DataFrame(0.0, index=weeks, columns=REGIONS)
    for year in range(weeks.min().year, weeks.max().year + 1):
        for date, name, regions in holidays_of_year(year):
            week = date - pd.Timedelta(days=date.dayofweek)
            if week in table.index:
                table.loc[week, regions] = table.loc[week, regions] + 1.0
    return table


# approximate school break weeks per region: the spring break by provincial custom and the two weeks around Christmas
def school_breaks(weeks):
    table = pd.DataFrame(0.0, index=weeks, columns=REGIONS)
    for year in range(weeks.min().year, weeks.max().year + 1):
        ontario = nth_weekday(year, 3, 0, 2)
        quebec = nth_weekday(year, 3, 0, 1)
        columbia = nth_weekday(year, 3, 0, 3)
        prairies = nth_weekday(year, 3, 0, 4)
        spring = [(ontario, 'Ontario'), (quebec, 'Quebec'), (columbia, 'British Columbia'), (columbia + pd.Timedelta(days=7), 'British Columbia'), (prairies, 'Prairies and Atlantic')]
        for week, region in spring:
            if week in table.index:
                table.loc[week, region] = 1.0
        christmas = pd.Timestamp(year=year, month=12, day=25)
        christmas = christmas - pd.Timedelta(days=christmas.dayofweek)
        for week in [christmas, christmas + pd.Timedelta(days=7)]:
            if week in table.index:
                table.loc[week, :] = 1.0
    return table


# real outside events as rows of name, first week, number of weeks and the size of the effect on orders by region (dates approximate, from public news reports)
def outside_events():
    everyone = {region: 1.0 for region in REGIONS}
    return [
        {'name': 'severe weather', 'start': '2022-09-19', 'weeks': 2, 'effect': {'Prairies and Atlantic': -0.07}},
        {'name': 'severe weather', 'start': '2022-12-19', 'weeks': 1, 'effect': {'Ontario': -0.08, 'Quebec': -0.08, 'British Columbia': -0.10}},
        {'name': 'wildfire smoke', 'start': '2023-05-08', 'weeks': 3, 'effect': {'Prairies and Atlantic': -0.03}},
        {'name': 'wildfire smoke', 'start': '2023-06-05', 'weeks': 4, 'effect': {'Ontario': 0.03, 'Quebec': 0.03}},
        {'name': 'wildfire smoke', 'start': '2023-08-14', 'weeks': 3, 'effect': {'British Columbia': -0.04}},
        {'name': 'severe weather', 'start': '2024-01-08', 'weeks': 2, 'effect': {'Prairies and Atlantic': -0.05, 'British Columbia': -0.06}},
        {'name': 'grocery boycott', 'start': '2024-04-29', 'weeks': 5, 'effect': {'Ontario': 0.05, 'Quebec': 0.03, 'British Columbia': 0.04, 'Prairies and Atlantic': 0.04}},
        {'name': 'sales tax holiday', 'start': '2024-12-16', 'weeks': 9, 'effect': {region: -0.03 * share for region, share in everyone.items()}},
        {'name': 'severe weather', 'start': '2025-02-10', 'weeks': 2, 'effect': {'Ontario': -0.07, 'Quebec': -0.09}},
    ]


# flags of the event kinds per week and region, and the true effect on the log of orders
def event_tables(weeks):
    kinds = ['severe weather', 'wildfire smoke', 'grocery boycott', 'sales tax holiday']
    flags = {kind: pd.DataFrame(0.0, index=weeks, columns=REGIONS) for kind in kinds}
    effect = pd.DataFrame(0.0, index=weeks, columns=REGIONS)
    for event in outside_events():
        start = pd.Timestamp(event['start'])
        for step in range(event['weeks']):
            week = start + pd.Timedelta(days=7 * step)
            if week in weeks:
                for region, size in event['effect'].items():
                    flags[event['name']].loc[week, region] = 1.0
                    effect.loc[week, region] = effect.loc[week, region] + size
    return flags, effect


# own price promotions: discount depth per week and region, national sales and regional flash sales at staggered weeks
def promotion_discounts(weeks, rng):
    table = pd.DataFrame(0.0, index=weeks, columns=REGIONS)
    for year in range(weeks.min().year, weeks.max().year + 1):
        boxing = pd.Timestamp(year=year, month=12, day=26)
        boxing = boxing - pd.Timedelta(days=boxing.dayofweek)
        friday = nth_weekday(year, 11, 3, 4) + pd.Timedelta(days=1)
        friday = friday - pd.Timedelta(days=friday.dayofweek)
        summer = nth_weekday(year, 6, 0, 1)
        national = [(boxing, 0.12), (friday, 0.10), (friday + pd.Timedelta(days=7), 0.08), (summer, 0.07)]
        for week, depth in national:
            if week in table.index:
                table.loc[week, :] = depth
        for region in REGIONS:
            yearweeks = [week for week in weeks if week.year == year and table.loc[week, region] == 0.0]
            if len(yearweeks) > 8:
                picks = rng.choice(len(yearweeks), size=4, replace=False)
                for pick in picks:
                    table.loc[yearweeks[pick], region] = float(rng.choice([0.05, 0.06, 0.08, 0.10]))
    return table
