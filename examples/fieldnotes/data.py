"""Fetch checksum-verified public inputs and construct the seven analysis designs."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

REV = "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae"
ROOT = f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{REV}/csv/"
SOURCES = {
    "elections": (
        "pscl/presidentialElections",
        "ca94c59fd590f3981cd08c15444cc642926aa2cb9207e4bd68fdcbc06dbfb594",
    ),
    "birth": ("MASS/birthwt", "29e8aa49c536dc72f9cbabd5658a9fd39cb5c0bd43dde4cb870f775f3fd259be"),
    "psychology": ("psych/bfi", "68ae71a96c2157b0c49b8d8f8ccaee1292f5e92adce9a3f202fdc7efac883dc9"),
    "survey": (
        "carData/GSSvocab",
        "5f3df1ca8b0a6c81f78108c99fa3a43b8467ff5b6a78766f5da9d3fe421e9566",
    ),
    "finance": (
        "datasets/EuStockMarkets",
        "aa5513f3ca55daf51294accae9a3f946e957ba53f405dc4fafb4e125e5c03818",
    ),
    "statistics": (
        "datasets/swiss",
        "e9ee520d190a6586bb3072d5b4cace46930ce3eb3c85ba6d70fc2afa1e37dae8",
    ),
    "growth": (
        "https://raw.githubusercontent.com/cran/hdm/82e5d709a5887ee593f720c27076fdc571940b13/data/GrowthData.rda",
        "f6bba708918c5a12f70920411b06e8b7491524729d6161f7a6d38b251b002fa8",
    ),
}


def read_source(case, directory):
    source, checksum = SOURCES[case]
    url = source if case == "growth" else ROOT + source + ".csv"
    path = Path(directory) / (case + Path(url).suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = path.read_bytes() if path.exists() else urlopen(url, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Source checksum changed: {url}")
    if not path.exists():
        path.write_bytes(data)
    if case == "growth":
        import rdata

        return rdata.read_rda(path)["GrowthData"].astype(float)
    return pd.read_csv(path, index_col="rownames")


def elections(d):
    # Join by election year; a gap in a state's record must stay a gap.
    d = d.set_index(["state", "year"]).sort_index()
    for gap in (4, 8):
        previous = d["demVote"].reset_index()
        previous["year"] += gap
        d[f"lag{gap}"] = previous.set_index(["state", "year"])["demVote"]
    d = d.reset_index().dropna()
    d = d.loc[d.year >= 1972].copy()
    d["south"] = d.south.astype(int)
    return d, ["lag4", "lag8", "south"], "demVote", ["lag4"]


def growth(d):
    features = d.columns.drop(["Outcome", "intercept"]).tolist()
    return d, features, "Outcome", ["gdpsh465"]


def birth(d):
    return d, ["age", "lwt", "smoke", "ptl", "ht", "ui"], "low", ["smoke", "ht"]


def psychology(d):
    # Reserve the target E4. Other extraversion items never enter any other score.
    keys = {
        "sociability": ["-E1", "-E2", "E3", "E5"],
        "agreeableness": ["-A1", "A2", "A3", "A4", "A5"],
        "conscientiousness": ["C1", "C2", "C3", "-C4", "-C5"],
        "neuroticism": ["N1", "N2", "N3", "N4", "N5"],
        "openness": ["O1", "-O2", "O3", "O4", "-O5"],
    }
    for label, items in keys.items():
        aligned = [7 - d[s[1:]] if s.startswith("-") else d[s] for s in items]
        d[label] = pd.concat(aligned, axis=1).mean(axis=1, skipna=False)
    features = list(keys) + ["age"]
    return d.dropna(subset=features + ["E4"]), features, "E4", ["sociability"]


def survey(d):
    d = d.dropna(subset=["year", "age", "educ", "nativeBorn", "gender", "vocab"]).copy()
    d["age_curve"] = ((d.age - 45) / 10) ** 2
    d["female"] = d.gender.eq("female").astype(int)
    d["us_born"] = d.nativeBorn.eq("yes").astype(int)
    d["decade"] = (d.year - 2000) / 10
    return d, ["educ", "age", "age_curve", "us_born", "female", "decade"], "vocab", ["educ"]


def finance(d):
    returns = 100 * np.log(d).diff()
    x = returns.shift(1).add_prefix("lag_")
    x["past5"] = returns.DAX.shift(1).rolling(5).mean()
    x["past20_abs"] = returns.DAX.abs().shift(1).rolling(20).mean()
    return x.assign(target=returns.DAX).dropna(), list(x), "target", ["lag_DAX"]


def statistics(d):
    d = d.rename(columns={"Infant.Mortality": "infant_mortality"})
    return d, d.columns.drop("Fertility").tolist(), "Fertility", ["Education"]


DESIGNS = {
    f.__name__: f for f in (elections, growth, birth, psychology, survey, finance, statistics)
}
