# Early illness warning from wearables

[![Run](https://github.com/Rakibul475/Health-Early-Warning/actions/workflows/run.yml/badge.svg)](https://github.com/Rakibul475/Health-Early-Warning/actions/workflows/run.yml)

Smartwatches and rings record resting heart rate, heart-rate variability (HRV), skin temperature, sleep and steps every day. Studies during COVID-19 found that resting heart rate rises, HRV falls and skin temperature climbs a few days **before** people feel sick ([Mishra et al., Nature Biomedical Engineering 2020](https://www.nature.com/articles/s41551-020-00640-6); [Quer et al., Nature Medicine 2021](https://www.nature.com/articles/s41591-020-1123-x)). This project builds an early-warning system on that idea and asks: **how many illnesses can we flag 1–3 days before symptoms, without drowning people in false alarms?**

## Results (100 people never seen in training, synthetic data)

Every detector gets the same false-alarm budget: **0.5 false alarms per person per month** (about one every two months).

| Detector | Illnesses flagged 1–3 days early | Median warning | PR-AUC (daily) |
|---|---|---|---|
| Z-score rule on resting heart rate | 20% | 1 day | 0.05 |
| Isolation forest (unsupervised anomaly detection) | 24% | 1 day | 0.06 |
| **Gradient boosting (supervised)** | **57%** | **2 days** | **0.26** |

- Combining all five signals, relative to each person's own normal, nearly **triples** the share of illnesses caught versus the single-signal heart-rate rule used in early studies.
- The most useful signals (`feature_importance.csv`) are **skin temperature** and **resting heart rate**, then sleep and HRV. Steps barely help, because people only move less *after* they feel ill.
- The unsupervised model barely beats the rule: hard workouts, alcohol and travel are also "anomalies", and without labels it can't tell them from illness.
- Mild illnesses (a quarter of the simulated ones) are often impossible to catch: their signal is smaller than normal day-to-day noise.

![results](results.png)

## How it works

- **Data:** 400 simulated people × 365 days (146,000 person-days, 855 illnesses). Each person has their own baselines, weekend and seasonal patterns, and daily noise. Illness signals start 1–4 days before symptoms and come in three strengths (mild, typical, strong), with effect sizes in the range the studies report (resting heart rate +3 to +7 bpm at typical strength). **Confounders** that also move the signals are built in: hard workouts, alcohol nights and travel.
- **Features:** each signal as a z-score against the person's own 28-day baseline (median and standard deviation), its 3-day average and its 2-day trend. The baseline ends 3 days earlier, so an illness that is starting doesn't hide itself by pulling up the baseline.
- **Target:** "symptoms start within the next 1–3 days", only on days the person isn't already sick.
- **Split by person:** 300 people train, 100 different people test, so the model must work for someone it has never seen.
- **Fair comparison:** each detector's alert threshold is set so it raises exactly the same number of false alarms on the test people.

## Run it

```bash
pip install -r requirements.txt
python early_warning.py                        # ~30 s
python early_warning.py --alarm-budget 1.0     # allow more false alarms, catch more
python early_warning.py --people 800 --seed 3  # a different simulated population
```

Outputs: `metrics.csv`, `feature_importance.csv`, `results.png` and `wearables_synthetic.csv` (6 MB, not committed; re-created on every run).

## Limits

Public wearable datasets with labelled illness dates aren't openly downloadable, so the data is simulated from published effect sizes. The numbers show how the methods compare under those assumptions, not how a real watch would score. This is a portfolio project, not a medical device.
