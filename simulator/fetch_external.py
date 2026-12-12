# download real public series used as external drivers and controls: daily weather by city, exchange rates, oil price, policy rate, unemployment and food prices
import io
import os
import json
import time
import requests
import pandas as pd

ROOTPATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNALPATH = os.path.join(ROOTPATH, 'data', 'external')

START = '2022-05-02'
END = '2026-11-29'

# cities that stand for the four regions, with coordinates, time zone and the weight of the city inside its region
CITIES = [
    {'region': 'Ontario', 'city': 'Toronto', 'lat': 43.65, 'lon': -79.38, 'zone': 'America/Toronto', 'weight': 1.0},
    {'region': 'Quebec', 'city': 'Montreal', 'lat': 45.50, 'lon': -73.57, 'zone': 'America/Toronto', 'weight': 1.0},
    {'region': 'British Columbia', 'city': 'Vancouver', 'lat': 49.28, 'lon': -123.12, 'zone': 'America/Vancouver', 'weight': 1.0},
    {'region': 'Prairies and Atlantic', 'city': 'Calgary', 'lat': 51.05, 'lon': -114.07, 'zone': 'America/Edmonton', 'weight': 0.5},
    {'region': 'Prairies and Atlantic', 'city': 'Winnipeg', 'lat': 49.90, 'lon': -97.14, 'zone': 'America/Winnipeg', 'weight': 0.25},
    {'region': 'Prairies and Atlantic', 'city': 'Halifax', 'lat': 44.65, 'lon': -63.57, 'zone': 'America/Halifax', 'weight': 0.25},
]


# one request with a few retries, returns the response or stops with the last error
def get_url(url, params):
    last = None
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=60, headers={'User-Agent': 'curl/8.5.0'})
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last = error
            time.sleep(3 * (attempt + 1))
    raise last


# daily mean temperature, rain and snow of one city from the Open-Meteo archive
def fetch_city_weather(city):
    params = {'latitude': city['lat'], 'longitude': city['lon'], 'start_date': START, 'end_date': END, 'daily': 'temperature_2m_mean,precipitation_sum,snowfall_sum', 'timezone': city['zone']}
    daily = get_url('https://archive-api.open-meteo.com/v1/archive', params).json()['daily']
    table = pd.DataFrame({'date': pd.to_datetime(daily['time']), 'temperature': daily['temperature_2m_mean'], 'precipitation': daily['precipitation_sum'], 'snowfall': daily['snowfall_sum']})
    table['region'] = city['region']
    table['city'] = city['city']
    table['weight'] = city['weight']
    return table


# daily weather of every region: the weighted mean of its cities
def fetch_weather():
    cities = pd.concat([fetch_city_weather(city) for city in CITIES], ignore_index=True)
    measures = ['temperature', 'precipitation', 'snowfall']
    weighted = cities[measures].multiply(cities['weight'], axis=0)
    weighted[['date', 'region']] = cities[['date', 'region']]
    return weighted.groupby(['region', 'date'], as_index=False)[measures].sum()


# daily series of the Bank of Canada Valet service as one table
def fetch_valet(series):
    url = 'https://www.bankofcanada.ca/valet/observations/' + ','.join(series) + '/json'
    rows = get_url(url, {'start_date': START, 'end_date': END}).json()['observations']
    table = pd.DataFrame({'date': pd.to_datetime([row['d'] for row in rows])})
    for name in series:
        table[name] = [float(row[name]['v']) if name in row else None for row in rows]
    return table


# one series of the FRED graph service as a table with a date and a value
def fetch_fred(name):
    text = get_url('https://fred.stlouisfed.org/graph/fredgraph.csv', {'id': name, 'cosd': START, 'coed': END}).text
    table = pd.read_csv(io.StringIO(text))
    table.columns = ['date', name]
    table['date'] = pd.to_datetime(table['date'])
    table[name] = pd.to_numeric(table[name], errors='coerce')
    return table


# monthly series of Statistics Canada by its vector number, the latest periods as a table with a date and a value
def fetch_statcan(vector, name, periods):
    last = None
    for attempt in range(4):
        try:
            response = requests.post('https://www150.statcan.gc.ca/t1/wds/rest/getDataFromVectorsAndLatestNPeriods', json=[{'vectorId': vector, 'latestN': periods}], timeout=60)
            response.raise_for_status()
            points = response.json()[0]['object']['vectorDataPoint']
            return pd.DataFrame({'date': pd.to_datetime([point['refPer'] for point in points]), name: [float(point['value']) for point in points]})
        except (requests.RequestException, KeyError, ValueError) as error:
            last = error
            time.sleep(3 * (attempt + 1))
    raise last


# download everything and write one file per source, with a small file that lists where each came from
def main():
    os.makedirs(EXTERNALPATH, exist_ok=True)
    weather = fetch_weather()
    weather.to_csv(os.path.join(EXTERNALPATH, 'weather_daily.csv'), index=False)
    print('weather rows ' + str(len(weather)))
    rates = fetch_valet(['FXUSDCAD', 'FXEURCAD'])
    rates.to_csv(os.path.join(EXTERNALPATH, 'exchange_rates_daily.csv'), index=False)
    print('exchange rate rows ' + str(len(rates)))
    policy = fetch_valet(['V39079'])
    policy.to_csv(os.path.join(EXTERNALPATH, 'policy_rate_daily.csv'), index=False)
    print('policy rate rows ' + str(len(policy)))
    oil = fetch_fred('DCOILWTICO')
    oil.to_csv(os.path.join(EXTERNALPATH, 'oil_wti_daily.csv'), index=False)
    print('oil rows ' + str(len(oil)))
    jobs = fetch_fred('LRUNTTTTCAM156S')
    jobs.to_csv(os.path.join(EXTERNALPATH, 'unemployment_monthly.csv'), index=False)
    print('unemployment rows ' + str(len(jobs)))
    food = fetch_statcan(41690974, 'foodcpi', 72)
    food.to_csv(os.path.join(EXTERNALPATH, 'food_cpi_monthly.csv'), index=False)
    print('food price index rows ' + str(len(food)))
    sources = {
        'weather_daily.csv': 'Open-Meteo historical weather API, https://open-meteo.com/en/docs/historical-weather-api, daily mean temperature, precipitation and snowfall for Toronto, Montreal, Vancouver, Calgary, Winnipeg and Halifax',
        'exchange_rates_daily.csv': 'Bank of Canada Valet API, https://www.bankofcanada.ca/valet/docs, series FXUSDCAD and FXEURCAD',
        'policy_rate_daily.csv': 'Bank of Canada Valet API, series V39079, target for the overnight rate',
        'oil_wti_daily.csv': 'FRED, Federal Reserve Bank of St. Louis, series DCOILWTICO, crude oil West Texas Intermediate in US dollars per barrel',
        'unemployment_monthly.csv': 'FRED, series LRUNTTTTCAM156S, unemployment rate of Canada, monthly, seasonally adjusted',
        'food_cpi_monthly.csv': 'Statistics Canada, table 18-10-0004-01, vector v41690974, consumer price index of food, Canada, 2002=100, through the web data service https://www.statcan.gc.ca/en/developers/wds',
        'window': START + ' to ' + END,
    }
    with open(os.path.join(EXTERNALPATH, 'sources.json'), 'w') as handle:
        json.dump(sources, handle, indent=1)


if __name__ == '__main__':
    main()
