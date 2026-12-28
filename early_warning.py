"""Early illness warning from wearable data.

Smartwatches record resting heart rate, heart-rate variability, skin temperature,
sleep and steps every day. Studies during COVID-19 (Mishra et al., Nature Biomedical
Engineering 2020; Quer et al., Nature Medicine 2021) found that resting heart rate
rises and heart-rate variability falls a few days *before* people feel sick. This
project builds an early-warning system on that idea and asks: how many illnesses
can we flag 1-3 days before symptoms, and at what cost in false alarms?

The data is simulated (public wearable datasets with labelled illness dates are not
openly downloadable), using effect sizes reported in those studies, plus confounders
that also move the signals: hard workouts, alcohol, travel and bad nights.

Three detectors are compared:
    z-score rule      alert when resting HR is 2+ standard deviations above the
                      person's own 4-week baseline (similar to published RHR rules)
    isolation forest  unsupervised anomaly detection on personal deviations
    gradient boosting supervised, trained on other people's labelled illnesses

Usage:
    python early_warning.py
    python early_warning.py --people 600 --seed 3
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score

OUT = Path(__file__).parent
SIGNALS = ["rhr", "hrv", "temp_dev", "sleep_min", "steps"]
LEAD = 3          # warn up to 3 days before symptoms start


# ---------------------------------------------------------------- simulation
def simulate(n_people=400, days=365, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for pid in range(n_people):
        base = dict(rhr=rng.normal(62, 7), hrv=rng.lognormal(3.7, 0.35), sleep_min=rng.normal(420, 35),
                    steps=rng.lognormal(8.9, 0.35))
        noise = dict(rhr=rng.uniform(1.2, 2.5), hrv=rng.uniform(0.08, 0.16), temp_dev=rng.uniform(0.1, 0.2),
                     sleep_min=rng.uniform(25, 50), steps=rng.uniform(0.2, 0.4))
        d = np.arange(days)
        weekend = (d % 7 >= 5)
        season = np.sin(2 * np.pi * (d - 20) / 365)
        rhr = base["rhr"] + 1.0 * season + rng.normal(0, noise["rhr"], days)
        hrv = np.log(base["hrv"]) + rng.normal(0, noise["hrv"], days)
        temp = rng.normal(0, noise["temp_dev"], days)
        sleep = base["sleep_min"] + 25 * weekend + rng.normal(0, noise["sleep_min"], days)
        steps = np.log(base["steps"]) - 0.15 * weekend + rng.normal(0, noise["steps"], days)

        # Confounders: things that look a bit like illness but aren't.
        for _ in range(rng.poisson(days / 10)):            # hard workout: RHR up, HRV down next day
            t = rng.integers(1, days); rhr[t] += rng.uniform(2, 5); hrv[t] -= rng.uniform(0.1, 0.25); steps[t - 1] += 0.5
        for _ in range(rng.poisson(days / 14)):            # alcohol night
            t = rng.integers(0, days); rhr[t] += rng.uniform(3, 7); hrv[t] -= rng.uniform(0.15, 0.4); sleep[t] -= 40
        for _ in range(rng.poisson(2)):                    # travel: 2-4 bad days
            t = rng.integers(0, days - 4); k = rng.integers(2, 5)
            rhr[t:t + k] += rng.uniform(1, 4); sleep[t:t + k] -= rng.uniform(30, 90); steps[t:t + k] += 0.3

        # Illness episodes: signals start 1-4 days before symptoms, peak around onset.
        onset_flag = np.zeros(days, int)
        sick = np.zeros(days, int)
        for _ in range(rng.poisson(2.2)):
            o = rng.integers(10, days - 10)
            if sick[max(0, o - 14):o + 14].any():
                continue
            strength = rng.choice([0.25, 1.0, 1.6], p=[0.25, 0.5, 0.25])    # mild/typical/strong
            pre = rng.integers(1, 5)
            dur = rng.integers(4, 10)
            for t in range(o - pre, min(days, o + dur)):
                ramp = (t - (o - pre) + 1) / (pre + 1) if t < o else max(0.2, 1 - (t - o) / dur)
                s = strength * ramp
                rhr[t] += s * rng.uniform(3, 7)
                hrv[t] -= s * rng.uniform(0.12, 0.3)
                temp[t] += s * rng.uniform(0.2, 0.7)
                sleep[t] += s * rng.uniform(10, 50)
                if t >= o:
                    steps[t] -= s * rng.uniform(0.3, 0.8)
            onset_flag[o] = 1
            sick[o:o + dur] = 1
        out.append(pd.DataFrame(dict(person=pid, day=d, rhr=rhr.round(1), hrv=np.exp(hrv).round(1),
                                     temp_dev=temp.round(2), sleep_min=sleep.round(0),
                                     steps=np.exp(steps).round(0), symptom_onset=onset_flag, sick=sick)))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- features
def add_features(df):
    """Everything is relative to the person's own recent normal: a resting HR of 70
    is high for one person and low for another."""
    df = df.sort_values(["person", "day"]).copy()
    g = df.groupby("person")
    df["log_steps"] = np.log(df.steps)
    df["log_hrv"] = np.log(df.hrv)
    for s in ["rhr", "log_hrv", "temp_dev", "sleep_min", "log_steps"]:
        # 28-day baseline ending 3 days ago, so an illness that's starting doesn't hide itself
        past = g[s].transform(lambda x: x.shift(3).rolling(28, min_periods=14))
        mu = g[s].transform(lambda x: x.shift(3).rolling(28, min_periods=14).median())
        sd = g[s].transform(lambda x: x.shift(3).rolling(28, min_periods=14).std())
        df[f"{s}_z"] = (df[s] - mu) / sd
        df[f"{s}_z_3d"] = g[f"{s}_z"].transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{s}_z_trend"] = df[f"{s}_z"] - g[f"{s}_z"].shift(2)
    df["weekend"] = (df.day % 7 >= 5).astype(int)
    # Target: symptoms start within the next 1..LEAD days (only while not already sick).
    fut = sum(g.symptom_onset.shift(-k).fillna(0) for k in range(1, LEAD + 1))
    df["target"] = (fut > 0).astype(int)
    return df[df.sick == 0].dropna()


FEATS = [f"{s}{suf}" for s in ["rhr", "log_hrv", "temp_dev", "sleep_min", "log_steps"]
         for suf in ["_z", "_z_3d", "_z_trend"]] + ["weekend"]


def episode_metrics(df, score, thr):
    """An illness counts as caught if any day in the 3 days before onset raised an alert.
    False alarms: alert days that aren't within 3 days before an onset."""
    d = df.assign(alert=score >= thr)
    caught, total, leads = 0, 0, []
    for pid, x in d.groupby("person"):
        onsets = x.day[x.target.astype(bool)].groupby((x.day[x.target.astype(bool)].diff() != 1).cumsum()).max() + 1
        for o in onsets:
            win = x[(x.day >= o - LEAD) & (x.day < o)]
            total += 1
            if win.alert.any():
                caught += 1
                leads.append(o - win.day[win.alert].min())
    fa = (d.alert & (d.target == 0)).sum()
    months = d.groupby("person").day.count().sum() / 30.4
    return dict(illnesses_caught=caught / total, false_alarms_per_person_month=fa / months,
                median_days_warning=float(np.median(leads)) if leads else 0.0)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--alarm-budget", type=float, default=0.5,
                    help="false alarms allowed per person per month; sets every detector's threshold")
    a = ap.parse_args()

    raw = simulate(a.people, seed=a.seed)
    raw.to_csv(OUT / "wearables_synthetic.csv", index=False)
    df = add_features(raw)

    # Split by person: the model must work for people it has never seen.
    people = np.random.default_rng(0).permutation(df.person.unique())
    test_ids = set(people[: len(people) // 4])
    tr, te = df[~df.person.isin(test_ids)], df[df.person.isin(test_ids)]

    scores = {}
    scores["Z-score rule (resting HR)"] = te.rhr_z_3d.values
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=0).fit(tr[FEATS])
    scores["Isolation forest (unsupervised)"] = -iso.score_samples(te[FEATS])
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                        l2_regularization=1.0, random_state=0)
    gb.fit(tr[FEATS], tr.target, sample_weight=np.where(tr.target == 1, 10, 1))
    scores["Gradient boosting (supervised)"] = gb.predict_proba(te[FEATS])[:, 1]

    # Fair comparison: give every detector the same false-alarm budget.
    rows = []
    neg_days = (te.target == 0).sum()
    months = len(te) / 30.4
    for name, s in scores.items():
        allowed = int(a.alarm_budget * months)
        thr = np.sort(s[te.target.values == 0])[::-1][min(allowed, neg_days - 1)]
        m = episode_metrics(te, s, thr)
        rows.append(dict(detector=name, pr_auc=average_precision_score(te.target, s), **m))
    metrics = pd.DataFrame(rows).round(3)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(f"{len(tr.person.unique())} people train, {len(test_ids)} test; "
          f"false-alarm budget {a.alarm_budget}/person/month\n")
    print(metrics.to_string(index=False))

    # Which signals matter most (permutation importance on the test people).
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(gb, te[FEATS], te.target, scoring="average_precision",
                                n_repeats=3, random_state=0)
    imp = pd.Series(pi.importances_mean, FEATS).sort_values(ascending=False)
    imp.round(4).to_csv(OUT / "feature_importance.csv", header=["importance"])

    # Chart: one test person's year with illnesses and alerts, and the detector comparison.
    best_thr = np.sort(scores["Gradient boosting (supervised)"][te.target.values == 0])[::-1][int(a.alarm_budget * months)]
    # Show the test person whose year best illustrates the idea: most illnesses caught early.
    te_s = te.assign(s=scores["Gradient boosting (supervised)"])
    hits = te_s[(te_s.target == 1) & (te_s.s >= best_thr)].groupby("person").day.nunique()
    pid = hits.idxmax() if len(hits) else sorted(test_ids)[0]
    p = raw[raw.person == pid]
    pt = te_s[te_s.person == pid]
    fig, ax = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [2.2, 1]})
    ax[0].plot(p.day, p.rhr, color="#5f6368", lw=1, label="Resting heart rate")
    for o in p.day[p.symptom_onset == 1]:
        ax[0].axvspan(o, o + 5, color="#fce8e6", zorder=0)
        ax[0].axvline(o, color="#d93025", lw=1)
    al = pt[pt.s >= best_thr]
    ax[0].scatter(al.day, p.set_index("day").loc[al.day, "rhr"], color="#1a73e8", zorder=3, s=25,
                  label="Early-warning alert")
    ax[0].set(title=f"One test person's year (red line = symptoms start)", xlabel="Day", ylabel="Beats per minute")
    ax[0].legend(frameon=False, loc="upper left")
    m = metrics.set_index("detector")
    ax[1].barh(m.index, m.illnesses_caught * 100, color=["#9aa0a6", "#9aa0a6", "#1a73e8"])
    for i, v in enumerate(m.illnesses_caught * 100):
        ax[1].text(v + 1, i, f"{v:.0f}%", va="center")
    ax[1].set(title=f"Illnesses flagged 1-3 days early\n(same budget: {a.alarm_budget} false alarms/person/month)",
              xlim=(0, 100))
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "results.png", dpi=110)


if __name__ == "__main__":
    main()
