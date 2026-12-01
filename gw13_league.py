"""GW13: candidate XIs scored against the Cocoa Season rivals on shared simulations.

Inputs: cache/gw13_detail.pkl = expected_points(..., detail=True) for GW13;
cache/gw12_rivals.json = league.picks() for each league entry, GW12.
Rivals are represented by their GW12 XI and captain -- their GW13 moves are
not visible until the deadline. Shared players cancel exactly.
"""
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
from fplmodel import league as L
from fplmodel.simulate import simulate_xi

det = pd.read_pickle("cache/gw13_detail.pkl")
ME = 9022396
st = L.standings(1015542).set_index("entry")
riv = {int(k): v for k, v in json.load(open("cache/gw12_rivals.json")).items() if int(k) != ME}
names = st["team"].to_dict(); gap = (st["total"] - st.loc[ME, "total"]).to_dict()

BASE = [385, 115, 4, 112, 68, 124, 453, 411, 379, 79]           # 10 common to all options
OPTS = {
    "no transfer (Anderson in XI)":   (BASE + [481], 411),
    "Anderson -> Wirtz":              (BASE + [366], 411),
    "Mitchell -> Calafiori (4-3-3)":  (BASE + [8], 411),
    "Anderson -> Wirtz, Tavernier C": (BASE + [366], 68),
}
ids = sorted({i for xi, _ in OPTS.values() for i in xi} | {i for r in riv.values() for i in r["xi"]})
_, per = simulate_xi(det, [i for i in ids if i in set(det["id"])], 411, n_sims=60_000, seed=13)
tot = lambda xi, c: sum(per.get(i, 0) for i in xi) + per.get(c, 0)
R = {k: tot(v["xi"], v["captain"]) for k, v in riv.items()}
rows = []
for lab, (xi, c) in OPTS.items():
    me = tot(xi, c); row = {"option": lab, "mean": round(me.mean(), 1), "sd": round(me.std(), 1)}
    for k, r in R.items():
        d = me - r
        row[f"margin vs {names[k]}"] = round(d.mean(), 1)
        row[f"P(win wk) {names[k]}"] = round((d > 0).mean() * 100, 1)
        row[f"P(lose lead) {names[k]}"] = round((r - me > -gap[k]).mean() * 100, 1)
    rows.append(row)
pd.set_option("display.width", 300)
print(pd.DataFrame(rows).set_index("option").T.to_string())
print("\nrival GW12 XIs used:", {names[k]: round(R[k].mean(), 1) for k in R})
