# Novelty assessment

Is anything here new? Papers are described in the [literature review](literature-review.md).

**Answer: no method in this project is new.** What may be of use to others is empirical: controlled comparisons, some with negative results, and one sharp question that the papers found here do not answer.

## Claim by claim

| # | Claim | Class | Closest work | Our evidence |
|---|---|---|---|---|
| 1 | Train a network on the data, then search a formula for the network | **Already established** | AI Feynman 2020, Cranmer 2020, Dhar 2026, PySR `denoise` | Two versions: worse than raw data, then inconclusive |
| 2 | Compare raw data, network and spline as targets, same search and budget | **Potentially novel**, as a small empirical result | Dhar 2026 compares networks with each other, not with raw data | Inconclusive, no sign of a gain: raw 68, network with f'' penalty 55, spline 57 of 400 laws |
| 3 | Use f' and f'' as a fingerprint that guides the operators | **Known combination** | NestyNet-SR (hints decide which rules run), GenSR (function families) | Tested twice, no gain |
| 4 | Read parity from f'' | **Known combination** | NestyNet-SR (reflection test), Chen 2020 | f'' beats raw values, but not the values with a constant and a line removed |
| 5 | Penalize the f'' of the network | **Already established** | Reinsch 1967, Bishop 1993 | No gain over early stopping; a spline is closer to the truth |
| 6 | Gauss-Newton or Newton instead of Adam for a small network | **Already established** | Hagan and Menhaj 1994, NestyNet I 2026 | Confirmed on clean data; no gain at 1% noise |
| 7 | Match the derivatives of a formula to estimated ones | **Already established**, and **not demonstrated** here | Schmidt and Lipson 2009, Fong 2023, Behmer 2026 | With **true** derivatives: no clear gain in laws found, closer values. Estimated ones: never built |
| 8 | An LLM steers the search and never writes formulas | **Already established**, and **not demonstrated** here | HybridSR 2026, LLM-PySR 2026 | No LLM ever split a budget here. A small model named the right hypothesis no better than chance |
| 9 | Split a budget between populations by their scores | **Already established** | AdaEvolve 2026, BaSE 2026 (bandits) | +2.5 points, too small to matter by our own rule |
| 10 | One population per hypothesis about the law, with a measured upper limit for perfect allocation | **Potentially novel**, as an empirical result | HybridSR compares with the best possible choice of search method, not of hypothesis | 61% against 31%, on laws chosen to allow this gain |
| 11 | Test advice against shuffled advice and a fixed rule | **Potentially novel** as a control, **not demonstrated** | LLM-ACES replaces the LLM with a bandit | Designed, not run |
| 12 | Report closeness and recovery separately | **Already established** | SRBench 2021, ERBench 2026 | Good practice, now used here |
| 13 | Simple benchmark laws are solved by random formulas and constant fitting | **Already established** | Towfighi 2019, Kronberger 2024 | Four of five laws on clean data |

"Potentially novel" means: a difference was found and no paper with the same thing. It does not mean that nobody has done it.

## The central question

> Can a network's learned function and its higher derivatives give useful information for finding a formula, beyond the raw values alone?

1. **Has it been studied?** In parts, yes. The exact controlled version, with one input and raw data as the baseline, was not found.
2. **Which parts exist?** f'' of a network to split problems with several inputs (PhyE2E, Ex-HiDeNN, NestyNet-SR). Estimated derivatives in the fitness (Schmidt and Lipson, Fong). Smoother networks as better targets (Dhar).
3. **Has anyone combined them?** Yes. NestyNet-SR combines most of them.
4. **Closest method?** NestyNet-SR for the whole, Fong 2023 for derivatives in the fitness.
5. **What would be different here?** Not the method. The **question of where a gain comes from.**
6. **Is that enough?** No longer likely. The first experiment of the [roadmap](experimental-roadmap.md) showed no clear gain even with true derivatives, so the plan stopped there.

### Why the question needs a sharper form

An f'' computed from a network is computed **from the same data**. It cannot contain facts about the law that the data does not have. If it helps, there are only three possible reasons:

- **Prior:** the smoother assumes a smooth law, and the law is smooth.
- **Weighting:** matching slopes counts errors differently, as another loss function would.
- **Guidance:** the search finds its way more easily, although the best formula is the same.

With several inputs, the use of f'' in PhyE2E is of the third kind: it splits the problem. With one input there is nothing to split. The papers read here do not separate these three reasons. A study that does would say when derivatives are worth it.

## What can be said, and what cannot

**Defensible**
- On our ten development laws, Gauss-Newton trains this network about 1,000 times closer to the truth than Adam at equal time on clean data, and the gain is gone at 1% noise.
- A penalty on f'' did not improve an early-stopped network, and a smoothing spline did better on the values.
- Searching a smoothed curve instead of the raw points showed no gain, with a network or a spline. On these laws, a gain in recovery above 1.5 points is outside the interval for the network with an f'' penalty.
- If the right hypothesis is known, giving it most of the budget finds many more laws. Two simple ways to find it do not.
- 65% of the runs filed as "missed" in the final test are within 1% (NRMSE) of the law inside the data.

**Not defensible**
- That a network, second derivatives or symmetry improve the discovery of laws.
- That an LLM improves the budget. It was never tested.
- That LLMs in general cannot do it. One small model, without its thinking mode, was asked.
- Any comparison with PySR, LLM-SR or NestyNet-SR. None was run.
- Anything about real data or several inputs.
- That following the scores helps in a way that matters.

## Limits of this assessment

- Papers were read in parts, and some only as abstracts or summaries. The marks are in the review.
- The nearest papers are from the last months before this review. Others are likely to appear or to have been missed.
- Statistics: our intervals cover seeds, and for some tests also a new draw of laws. Ten laws are few.
