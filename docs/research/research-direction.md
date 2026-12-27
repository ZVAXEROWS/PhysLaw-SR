# Research direction

**Outcome:** D1 was [tested](../true-derivatives-plan.md#result) and not supported: even true derivatives gave no clear gain in laws found. By the rule fixed in advance the study stops here. The text below is the plan as it was written before the test.

## Which direction

| Direction | Literature | Our evidence | Verdict |
|---|---|---|---|
| Network-assisted search | Crowded | No gain | Keep only as one source of smooth curves |
| **Derivatives to guide the search** | Methods exist, **the reason for a gain is not separated** | Never tested here | **Recommended** |
| Properties: parity, shape | NestyNet-SR is far ahead | Fingerprint failed twice; parity does not need f'' | Stop for one input |
| LLM budgets | HybridSR and LLM-PySR do it already | Never tested; needs a strong model, which costs money | Pause. Keep the records |
| Everything combined | – | No part has shown a gain | No reason to combine |

This keeps the original motivation, first and second derivatives, and turns it into a question that a small project can answer.

## The question

> When derivatives are estimated from the same noisy values, do they help symbolic regression find the right law? If so, is it because of the smoothness that was assumed, because errors are weighted differently, or because the search is guided better?

## Hypotheses

- **D1, ceiling.** With the **true** f' and f'' in the fitness, the search finds more laws than with values alone, at equal cost.
- **D2, estimated.** With f' and f'' **estimated** from the data, part of that gain stays.
- **D3, reason.** The gain is larger than that of the same smoother used for the **values only**.
- **D4, order.** f'' adds something beyond f'. We expect this to fail first, because the error of an estimated f'' is several times larger: in our smoothing test about 17% at 1% noise and 85% at 10%, against 2% and 19% for f'.

D1 comes first because it can end the study cheaply: if perfect derivatives do not help, estimated ones cannot.

## Method

- The fitness error becomes a weighted sum: values, plus slope, plus curvature, each divided by its own spread. The weights are chosen on tuning seeds only.
- The derivatives of a formula are computed exactly from its tree. Each one counts as a further evaluation, so all arms pay the same.
- Constants are fitted to the same sum.
- **Final selection always uses raw validation values.** So a gain can only come from the search.
- The rest of the search does not change.

## Arms

| Arm | Fitness sees | Answers |
|---|---|---|
| Values | Raw y | Baseline |
| Smooth values | y from the smoother | Is it only the smoothing? |
| + true f' / + true f' and f'' | Perfect derivatives | Ceiling (D1) |
| + estimated f' | Smoother's f' | D2 |
| + estimated f'' | Smoother's f'' | D4 |
| + estimated f' and f'' | Both | D2, D4 |
| Derivatives also in the selection | Both | Does it matter where they are used? |

The smoother is the spline, which was best on the values from 3% noise on. The network, trained with Gauss-Newton, is a second smoother: at 1% noise its slopes were closer to the truth than the spline's.

**Outside baselines:** PySR with its default loss, PySR with `denoise`, and PySR with the derivative loss. Fong's method if its code is available.

## Data

- New development laws and new test laws. The ten present ones have been used many times.
- One input, laws from the five families, plus oscillating and mixed ones, where slopes should matter most.
- Noise 0, 1, 3 and 10%. Points: 20, 60 and 200.

## Measures

Main: share of runs that recover the law. Second: NRMSE inside and beyond the data. Also: evaluations until recovery, slope error. Closeness and recovery are never merged into one number.

## How it can fail

- Estimated slopes are poor at the ends of the range and pull the search to wrong formulas.
- The search copies the errors of the smoother.
- More terms to compute leave fewer formulas to try.
- The noise is so high that no method can find the law. The ceiling arm shows this.

## What decides it

- **Supports:** estimated derivatives beat both "values" and "smooth values" on recovery, with intervals over seeds and laws above zero, on test laws and also in PySR.
- **Falsifies:** true derivatives do not help (D1 fails), or estimated ones do no better than "smooth values" (D3 fails). Then the derivatives are only smoothing under another name. That is a clear result too, and worth reporting.
