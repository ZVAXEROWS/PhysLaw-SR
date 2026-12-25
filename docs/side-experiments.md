# Side experiments: neural network and second derivatives

Status: A is built and run (results below). B has not started, because A did not meet its start rule.

Both ideas come from the project owner. They stay outside the main system, so they cannot affect the LLM allocator result. They reuse phase 1: same laws, data splits, recovery check and evaluation counter.

## A. Equation from a trained network

**Idea:** train a network on the data, then find a simple equation that describes what the network learned.

**Setup:** one small network (one input, one hidden layer of 16 tanh units, one output) trained on the train split. The phase 1 search then fits the network's outputs on a dense grid instead of the raw data. Recovery is judged against the true law, never against the network.

| Arm | Search target | Tests |
|---|---|---|
| Raw | Noisy data | Phase 1 as it is |
| Network | Network outputs | Does the network help? |
| Spline | Smoothing spline outputs | Is it the network, or would any smoothing do? |

Run at several noise levels. With clean data I expect no gain, because the network only adds its own error. It has a chance when noise is high.

**Limits:** the network is only trusted inside the training range, so the grid stays there. Network training cost is reported separately.

### Results

Five laws, seeds 0 to 4, 100,000 evaluations per run. Full output: [results/experiment-a.txt](../results/experiment-a.txt).

| Noise | Raw | Network | Spline |
|---|---|---|---|
| 0 | 21/25 | 14/25 | 20/25 |
| 1% | 16/25 | 9/25 | 14/25 |
| 3% | 14/25 | 10/25 | 8/25 |
| **Total recovered** | **51/75** | **33/75** | **42/75** |
| Ceiling (correct formula given) | 70/75 | 62/75 | 66/75 |

On the same law, seed and noise, Network beat Raw 3 times and lost 21 times. Spline beat Raw 3 times and lost 12 times.

**Reading:** at no noise level did the network help. Even on clean data it recovered fewer laws, often returning a close imitation of the law instead. The likely reason is that the smoothed curve carries its own small errors, and the search fits those too.

**Limits:** five seeds, one network size, one training recipe and a fifth of the phase 1 budget. The three noise levels reuse the same seeds, so the 75 runs are not fully independent.

## B. Second derivatives

This is two different ideas, tested separately.

**B1. In the weight updates.** Normal backpropagation uses the first derivative of the loss with respect to the weights. Second-order methods also use curvature.

| Arm | Uses |
|---|---|
| Adam | First derivatives |
| Gauss-Newton | Approximate second derivatives |
| Newton | True second derivatives |

Compare the validation error at equal training time, then the recovery rate through experiment A.

**B2. In the function itself.** Even and odd describe `f(x)`, not the weights. `f'` flips parity (x² is even, 2x is odd) and `f''` restores it. Two possible uses:
- **Smoothness:** add a penalty on the network's `f''`, so it does not bend to follow noise. This needs no extra data.
- **Symmetry check:** if the data covers both sides of zero, test whether `f` is even or odd and pass that to the fingerprint layer. The five current laws use only x > 0, so this needs new laws such as `x²`, `x³` and `cos(x)`.

Matching the network's `f''` to one estimated from the data is not planned, because noise makes that estimate very poor.

## Order

1. A, with Adam.
2. B2 smoothness, as one more arm in A.
3. B1.
4. B2 symmetry, only if phase 2's fingerprint needs it.

Start B only if A shows the network arm beating Raw at some noise level. If Spline does as well, the network is not needed.

NumPy and SciPy are enough at this size, so no new library is needed.
