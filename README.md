# Heating Fault Lab

**A detector caught 598 of 600 simulated faults and still raised 1,096 alerts outside fault windows.** I tested why a high event hit rate can hide an unusable alarm burden. [Explore the results](https://sunknight0328.github.io/#heat) or [inspect all 100 runs](stress.csv).

## What a single day of calibration buys

The AI-assisted [stress test](stress.py) adds a fixed +0.6 °C bias to a simulated coil sensor. A correction estimates the mean residual over a known fault-free commissioning day and subtracts it from later readings. This calibration never sees a scored event.

| Synthetic coil measurement | Correction | Events detected | Other alarm starts | Starts per 100 reference hours |
| --- | --- | ---: | ---: | ---: |
| No offset | None | 600 / 600 | 14 | 0.046 |
| No offset | Day one | 600 / 600 | 16 | 0.053 |
| Offset present on day one | None | 598 / 600 | 1,096 | 3.638 |
| Offset present on day one | Day one | 600 / 600 | 16 | 0.053 |
| Offset begins on day eight | None | 599 / 600 | 580 | 1.925 |
| Offset begins on day eight | Day one | 599 / 600 | 633 | 2.101 |

**The timing matters.** With a bias present from commissioning, one day of centring removed 1,080 reference alarms. When the same bias appeared a week later, the correction added 53. A one-time adjustment cannot track a later change. The identical corrected counts for a constant offset and no offset follow from subtracting the mean. They do not demonstrate robustness to arbitrary sensor drift.

Run `python stress.py` after installing NumPy to regenerate [stress.csv](stress.csv). Seeds 0–99 vary weather and measurement noise while repeating the same six injection windows. Every method discards the first test day, resets alarm state and scores the same remaining 13 days. Each row above pools 30,125 reference hours. These are 100 simulated sequences with a shared design, not 600 independent buildings. The original single-seed example below keeps all 14 test days.

The study also isolates the input change. Room temperature detected 50/600 events. On the coil, dropping the command from the regression still detected 600/600. The generator computes the command from the other predictors, so it provides little extra information here.

## Research context

A pilot using public data compared physical residuals, Isolation Forest, regression and masked self-supervision across 159 evaluable fault injections. All four room-only methods missed all 12 stuck-open hot-water valve events. A coil model with equipment signals flagged five of those 12 events, with 6.25 new alarms per 100 reference hours.

These figures summarize the original pilot. The code here is a **new AI-assisted synthetic demonstration** of the evaluation problem. It contains no original research code or real measurements. Its two simple regressions cannot reproduce the pilot or establish which method works best in a building.

## Run the synthetic example

Use Python 3.10 or newer. After installing NumPy, the example runs offline on a CPU.

```sh
python -m pip install -r requirements.txt
python heating.py
python -m unittest -v
```

The script prints JSON. This run used seed 42, Python 3.13.5 and NumPy 2.5.4.

| Synthetic signal | Fault events hit | New reference alarms | Reference hours | Starts per 100 reference hours |
| --- | ---: | ---: | ---: | ---: |
| Room temperature | 1 / 6 | 1 | 325.25 | 0.307 |
| Coil temperature | 6 / 6 | 0 | 325.25 | 0.000 |

The generator deliberately gives the coil a strong, direct response to valve position. The room response is weaker, delayed and noisy. A zero count over this short example offers little evidence about long-run alarm rates.

## What to inspect

1. **Signals.** [The simulator](heating.py) produces five weeks at 15-minute intervals. A stuck valve forces its actual position fully open while the command stays unchanged. The room baseline uses outdoor temperature and occupancy. The coil baseline also observes the valve command. Neither sees the actual position.
2. **Time split.** Each least-squares baseline fits the first 14 days. The following seven days set the 99th percentile of its positive-direction residual score (observed minus predicted temperature). Both blocks are fault-free. The last 14 days contain all six injections. The threshold stays fixed, and a new alarm requires two consecutive readings above it.
3. **Event hits.** Find rising edges of the alarm across the entire test sequence before applying any event masks. A window includes its start and excludes its end. It receives one hit if at least one alarm starts inside. An earlier alarm that remains active through the window earns no hit.
4. **Reference rate.** Count alarm starts outside the event windows, divide by time outside those windows and multiply by 100. Here, the six injections occupy 10.75 of 336 test hours. An alarm continuing past an event boundary adds no new start. Any delayed response beginning outside a window counts toward this rate.

The [tests](test_heating.py) cover boundaries, repeated alarms, adjacent events, invalid time ranges, the persistence rule and the effect of changing test targets on fitted parameters and thresholds.
