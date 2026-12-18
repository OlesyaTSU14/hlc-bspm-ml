import numpy as np
import pandas as pd
from pylidlight import DB, Measure, measure_to_graph, Channel, ALTITUDES

def extract_m(morses, num):
    return [v[num] for v in morses]

def rmse(v1, v2):
    diff = (v1 - v2)**2
    return np.sqrt(diff.mean())

def cutoff(m, part):
    N = len(m)
    offset = int(N * part)
    if offset > 0:
        return np.array(m[offset:-offset])
    return np.array(m)

def average_value(arr):
    median = np.median(arr)
    rmse_median =  rmse(arr, median)

    mean = np.mean(arr)
    rmse_mean = rmse(arr, mean)
    return (median, rmse_median), (mean, rmse_mean)

def prepare_m(db, d, *, N, part, use_median):
    hm, _, mm = db.get_lidar_measurements(d, Channel.MAIN)
    hp, _, mp = db.get_lidar_measurements(d, Channel.PARALLEL)

    if len(mm) == 0 and len(mp) == 0:
        print(f"ZERO WARN: data_id = {d.id}")
        return [None for _ in N]

    result = []
    for n in N:
        mmn = extract_m(mm, n)
        mmn = cutoff(mmn, part=part)

        mpn = extract_m(mp, n)
        mpn = cutoff(mpn, part=part)

        assert len(mmn) != 0 or len(mpn) != 0

        arr = np.concatenate([mmn, mpn])
        (med, err_med), (mea, err_mea) = average_value(arr)
        val = med if use_median else mea
        result.append( val )

    return result



def prepare_dataset(measurements: list, target: list, *, altitudes, use_median, part):
    db = DB("data.db")
    place = db.get_place('Lidar(Tomsk)')
    data = db.get_lidar_data(place)

    df = {
        "t": [],
        "date": [],
    }
    target_features = []
    for t in target:
        name = f'm{t+1:02d}'
        target_features.append(name)
        df[name] = []

    features = []
    for meas in measurements:
        for alt in altitudes:
            name = f'{meas.name}_{alt:.2f}'
            assert name not in df
            df[name] = []
            features.append(name)

    for d in data:
        ms = prepare_m(db, d, N=target, use_median=use_median, part=part)
        if any([v is None for v in ms]):
            print("WARN EMPTY", d.date_started_at)
            continue

        df["t"].append(d.timestamp_started_at)
        df["date"].append(d.date_started_at)

        for k, v in zip(target_features, ms):
            df[k].append(v)

        for meas in measurements:
            _, values = db.get_era5_measurements_approx(place, meas, d.timestamp_started_at, altitudes=altitudes)
            assert len(values) == len(altitudes)
            for alt, v in zip(altitudes, values):
                name = f'{meas.name}_{alt:.2f}'
                df[name].append(v)

    df = pd.DataFrame(df)
    return df, features, target_features


def prepare_parts(measurements: list, target: list, *, part=0.2, altitudes=ALTITUDES, use_median=True):
    df, features, target_features = prepare_dataset(measurements, target, altitudes=altitudes, use_median=use_median, part=part)

    part1 = df[df["date"] >= "2020-01-01 00:00:00+00:00"]
    print("PART1: ", part1.shape, part1["date"].min(), part1["date"].max())

    part2 = df[df["date"] < "2016-02-01 00:00:00+00:00"]\
        .sort_values("date", ascending=False)\
        .head(100 - part1.shape[0])
    print("PART2: ", part2.shape, part2["date"].min(), part2["date"].max())

    validation = pd.concat([part1, part2]).sort_values("date")
    idx = df.index.symmetric_difference(validation.index)
    pool = df.iloc[idx]
    short = pool[
        (pool["date"] >= "2016-02-01 00:00:00+00:00")
        &
        (pool["date"] < "2020-01-01 00:00:00+00:00")
    ]
    full = pool
    return df, short, full, validation, features, target_features
