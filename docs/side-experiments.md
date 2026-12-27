# Side experiments: neural network and second derivatives

> **This page is the original plan, kept as it was.** Its rule "start B only if A wins" closed B1 and B2 before anything was tested. That was a mistake: they do not depend on A. Both are open again and have their own plan and results: [second derivatives](second-order-plan.md).

Status of A: built and run on the branch `experiment-a-network` (not merged). The network did worse than raw data: 33 against 51 of 75 laws, a smoothing spline 42. Full output: `results/experiment-a.txt`. Its network was undertrained; a [better one](network-experiment-plan.md) gave no clear answer.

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
