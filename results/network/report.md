# Network-assisted symbolic regression: results

```
development laws: decides nothing

noise                                0           0        0.01        0.01
medians over all laws         original     network    original     network
accuracy %                         100         100        99.6        99.6
accuracy %, inside data            100         100        99.9        99.9
accuracy %, beyond data            100         100        98.9        99.2
training seconds                     0         1.1           0        1.45
prediction seconds                   0     0.00016           0    0.000164
search seconds                    10.7        10.3        11.6          13
total seconds                     10.7        11.5        11.6        14.6
evaluations                     100000      100000      100000      100000
exact matches                       29           3           0           0
recovered (1% rule)                 29          25           9           7
no usable value somewhere            0           0           0           0
undecided or failed                  0           0           0           0
runs per column: 50

for information
  recovery, network - original = -0.060 (95% interval -0.140 to +0.020)
  noise 0: log10 error ratio +0.424 (95% interval -0.129 to +0.947)
  noise 0.01: log10 error ratio +0.057 (95% interval -0.180 to +0.301)

VERDICT
log10(RMSE network / RMSE original) = +0.240 (95% interval -0.054 to +0.525): inconclusive
  with laws resampled too -0.180 to +0.610: no claim beyond these laws
```

**Accuracy %** is 100 · max(0, 1 − MAE / output range). A flat line at the mean already gets about 75%, so read it with MAE and RMSE. **Exact** means the same formula, with constants that make no visible difference (1e-6 of the range). The network's own small error often exceeds that even on clean data, so compare **Recovered** (constants within 1%).

Errors are medians over 5 seeds. Equations and plots show seed 7200, the first one, always. All others are in `log.jsonl` and `predictions/`.

![All laws, noise 0](plots/all_laws_noise0.svg) ![All laws, noise 0.01](plots/all_laws_noise0.01.svg)

## exp_two_rates

True function: `((3 * exp((-0.4 * x))) - (3 * exp((-2 * x))))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.000579 | 0.000956 | 0.00233 | 0.00257 | 100 | 2.72e-05 | 0.00159 | 2/5 | 2/5 |
| network | 0.00294 | 0.00574 | 0.0187 | 0.0146 | 99.8 | 0.00031 | 0.00961 | 0/5 | 0/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 8.86 | 8.86 | 100000 |
| network | 1.56 | 0.000414 | 15.9 | 17.2 | 100000 |

- original: `(((0.67032 ** (x + 6.12904)) * (33.9148 + 0.906471)) + ((0.135335 ** (x - -1.84536)) * -120.22))`
- network: `(((0.593726 ** (x - 2.64363)) * ((x + -0.629369) / (x + 0.310146))) + ((x / (x * (0.0338121 + x))) - (4.21859 / 148.717)))`

![Functions](plots/exp_two_rates_noise0_functions.svg)
![Errors](plots/exp_two_rates_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.0061 | 0.00855 | 0.0188 | 0.0235 | 99.6 | 0.00208 | 0.0141 | 0/5 | 0/5 |
| network | 0.00346 | 0.0051 | 0.018 | 0.014 | 99.8 | 0.00352 | 0.00786 | 0/5 | 0/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 8.8 | 8.8 | 100000 |
| network | 3.18 | 0.000355 | 16.7 | 19.9 | 100000 |

- original: `(((0.537645 ** (x - 2.11244)) * ((x + -2.72831) / x)) - (-10.1051 / (x + (x * x))))`
- network: `(((0.630086 ** (x - 2.7971)) * ((x + -0.529865) / x)) + (-21593.1 / (-53948.4 * (x - 0.245352))))`

![Functions](plots/exp_two_rates_noise0.01_functions.svg)
![Errors](plots/exp_two_rates_noise0.01_errors.svg)

## exp_line

True function: `((4 * exp((-1 * x))) + (0.5 * x))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 2.35e-13 | 4.42e-13 | 1.68e-12 | 1.23e-13 | 100 | 5.51e-13 | 5.2e-14 | 4/5 | 4/5 |
| network | 8.66e-06 | 1.06e-05 | 4.02e-05 | 3.5e-06 | 100 | 4.68e-06 | 1.15e-05 | 0/5 | 4/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.1 | 10.1 | 100000 |
| network | 1.02 | 0.000166 | 10 | 11.1 | 100000 |

- original: `((x * 0.500016) - (-2.3073 * exp((11.0566 / (-0.00150701 / (-1.00007 + exp((0.000136281 * x))))))))`
- network: `((0.500057 + exp((0.193869 * ((x / -0.174482) + (x / ((0.0013889 / x) + (exp((0.333812 * x)) + ((-0.258389 * x) - 1.00981)))))))) * x)`

![Functions](plots/exp_line_noise0_functions.svg)
![Errors](plots/exp_line_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.00211 | 0.00302 | 0.00771 | 0.000756 | 99.9 | 0.000961 | 0.00495 | 0/5 | 1/5 |
| network | 0.003 | 0.00464 | 0.0124 | 0.00101 | 99.9 | 0.0012 | 0.00759 | 0/5 | 2/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 20.3 | 20.3 | 100000 |
| network | 2.42 | 0.000198 | 17.7 | 20.7 | 100000 |

- original: `((-4.01012 * (-0.466167 - (-0.469186 + exp((-0.995595 * x))))) + (x / 1.98952))`
- network: `(0.222234 - (x * ((-0.190028 - (2.27462 / (-1.08121 + exp((1.66462 * x))))) * 2.39514)))`

![Functions](plots/exp_line_noise0.01_functions.svg)
![Errors](plots/exp_line_noise0.01_errors.svg)

## pow_inverse_line

True function: `((3 * (x ** -0.6)) + (0.5 * x))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 6.78e-15 | 8.4e-15 | 1.69e-14 | 1.78e-15 | 100 | 4.58e-15 | 1.27e-14 | 4/5 | 4/5 |
| network | 2.53e-05 | 3.75e-05 | 9.5e-05 | 6.23e-06 | 100 | 1.19e-05 | 6.07e-05 | 0/5 | 4/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10 | 10 | 100000 |
| network | 1.11 | 0.000153 | 10.1 | 11.2 | 100000 |

- original: `(((x ** -0.6) * 3) + (0.5 * x))`
- network: `((((x ** -0.600166) * 5.99909) + x) * 0.500082)`

![Functions](plots/pow_inverse_line_noise0_functions.svg)
![Errors](plots/pow_inverse_line_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.0103 | 0.0159 | 0.0419 | 0.00253 | 99.4 | 0.00327 | 0.0263 | 0/5 | 2/5 |
| network | 0.0289 | 0.0481 | 0.135 | 0.00695 | 98.4 | 0.0029 | 0.0799 | 0/5 | 1/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.9 | 10.9 | 100000 |
| network | 1.35 | 0.000155 | 13.4 | 14.8 | 100000 |

- original: `((3.00052 / (x ** 0.600405)) - (-0.499928 * x))`
- network: `((x * (14.8131 * 0.033754)) + (3.00032 * (x ** -0.600545)))`

![Functions](plots/pow_inverse_line_noise0.01_functions.svg)
![Errors](plots/pow_inverse_line_noise0.01_errors.svg)

## pow_decay

True function: `(5 / (1 + (x ** 1.5)))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 4.97e-12 | 6.53e-12 | 2.56e-11 | 5.42e-12 | 100 | 8.09e-12 | 1.23e-12 | 3/5 | 3/5 |
| network | 5.87e-06 | 1.01e-05 | 6.78e-05 | 9.66e-06 | 100 | 1.19e-05 | 5.45e-06 | 0/5 | 3/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.2 | 10.2 | 100000 |
| network | 0.456 | 0.000155 | 10.1 | 10.6 | 100000 |

- original: `(5 / ((x ** 1.5) - -1))`
- network: `(-5.00023 / (-1.00009 - (x ** 1.50003)))`

![Functions](plots/pow_decay_noise0_functions.svg)
![Errors](plots/pow_decay_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.00742 | 0.00918 | 0.0171 | 0.0207 | 99.8 | 0.00466 | 0.014 | 0/5 | 1/5 |
| network | 0.00489 | 0.00662 | 0.0317 | 0.0108 | 99.9 | 0.00443 | 0.00746 | 0/5 | 2/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 15.4 | 15.4 | 100000 |
| network | 1.46 | 0.000329 | 12.6 | 14.2 | 100000 |

- original: `(-5.01605 / (-1.00497 - (x ** 1.50552)))`
- network: `((-3.09751 / (-1.00256 - (x ** 1.50447))) * 1.61732)`

![Functions](plots/pow_decay_noise0.01_functions.svg)
![Errors](plots/pow_decay_noise0.01_errors.svg)

## log_square

True function: `((0.5 * (x * x)) + (3 * log(x)))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.0102 | 0.0201 | 0.0695 | 0.000451 | 100 | 0.00105 | 0.0336 | 1/5 | 1/5 |
| network | 0.019 | 0.037 | 0.126 | 0.000784 | 99.9 | 0.00179 | 0.0618 | 0/5 | 1/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 13.8 | 13.8 | 100000 |
| network | 0.966 | 0.000155 | 10.3 | 11.2 | 100000 |

- original: `(((x ** 0.00859174) * 350.783) - (316.065 - (((x ** 2.00769) + -70.6221) / 2.03465)))`
- network: `(((x / (x ** -0.488105)) * (-25.9921 + 25.2747)) - (((-59.903 - (x ** 1.79348)) * (x ** 0.0538114)) - -59.6859))`

![Functions](plots/log_square_noise0_functions.svg)
![Errors](plots/log_square_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.424 | 0.85 | 3.09 | 0.0179 | 98.8 | 0.0343 | 1.42 | 0/5 | 0/5 |
| network | 0.222 | 0.396 | 1.26 | 0.0113 | 99.4 | 0.0366 | 0.66 | 0/5 | 0/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 14.6 | 14.6 | 100000 |
| network | 1.37 | 0.000161 | 11.2 | 12.7 | 100000 |

- original: `((-2.81675 / (x ** 0.541731)) - ((x + exp((x ** 0.632903))) * -0.895103))`
- network: `((((x - 3.61574) / (x ** 0.283729)) * (2.77202 + x)) + 10.3855)`

![Functions](plots/log_square_noise0.01_functions.svg)
![Errors](plots/log_square_noise0.01_errors.svg)

## log_squared_line

True function: `((2 * (log(x) * log(x))) + x)`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.00107 | 0.00177 | 0.00753 | 0.000109 | 100 | 0.000474 | 0.00289 | 1/5 | 1/5 |
| network | 0.00121 | 0.00236 | 0.0082 | 0.000115 | 100 | 0.000166 | 0.00395 | 1/5 | 2/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.5 | 10.5 | 100000 |
| network | 1.32 | 0.000156 | 10.7 | 13.9 | 100000 |

- original: `(x + (log(x) * (2 * log(x))))`
- network: `(x + (log(x) * (2.00003 * log(x))))`

![Functions](plots/log_squared_line_noise0_functions.svg)
![Errors](plots/log_squared_line_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.0605 | 0.105 | 0.314 | 0.00658 | 99.6 | 0.0133 | 0.174 | 0/5 | 2/5 |
| network | 0.14 | 0.244 | 0.724 | 0.0132 | 99 | 0.0252 | 0.406 | 0/5 | 1/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.9 | 10.9 | 100000 |
| network | 1.48 | 0.000154 | 17.5 | 18.8 | 100000 |

- original: `(x + (log(x) * (1.99491 * log(x))))`
- network: `(x + (log(x) * (1.99473 * log(x))))`

![Functions](plots/log_squared_line_noise0.01_functions.svg)
![Errors](plots/log_squared_line_noise0.01_errors.svg)

## poly_cubic

True function: `(((0.2 * ((x * x) * x)) - (1.5 * (x * x))) + (3 * x))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 5.28e-15 | 9.59e-15 | 4.26e-14 | 1.28e-15 | 100 | 2.56e-15 | 1.55e-14 | 4/5 | 4/5 |
| network | 0.000102 | 0.000152 | 0.000387 | 2.58e-05 | 100 | 4.28e-05 | 0.000248 | 1/5 | 3/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.8 | 10.8 | 100000 |
| network | 1.3 | 0.000146 | 10.3 | 12.8 | 100000 |

- original: `(((((((6.21584 * 6.59852) / (-1.17393 - x)) + x) + ((2.5523 / x) ** (1.00111 * x))) / 4.50018) / exp(((0.483274 * x) - x))) - -7.40422)`
- network: `(((exp((0.545936 * (-5.24786 + x))) - 1.10038) + ((2.59521 / x) ** (0.225325 * x))) * ((x / ((x * 1.11407) - (-0.519313 + x))) + 5.57216))`

![Functions](plots/poly_cubic_noise0_functions.svg)
![Errors](plots/poly_cubic_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.0292 | 0.0593 | 0.221 | 0.00318 | 99.9 | 0.00227 | 0.0992 | 0/5 | 1/5 |
| network | 0.0476 | 0.093 | 0.323 | 0.00564 | 99.8 | 0.00418 | 0.155 | 0/5 | 0/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 19.2 | 19.2 | 100000 |
| network | 1.31 | 0.000139 | 10.7 | 12.2 | 100000 |

- original: `((-1.73971 + (x + 1.7439)) - ((x - 1.73107) * ((-0.200064 * x) * (-5.76485 + x))))`
- network: `(((-4.32201 + x) + ((3.77038 / x) ** (x - -0.3066))) * ((exp((0.826308 * x)) / (4.36513 * x)) + 0.203035))`

![Functions](plots/poly_cubic_noise0.01_functions.svg)
![Errors](plots/poly_cubic_noise0.01_errors.svg)

## poly_quartic

True function: `(((0.05 * ((x * x) * (x * x))) - (x * x)) + 3)`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 1.9e-14 | 3.99e-14 | 2.13e-13 | 1.47e-15 | 100 | 4.88e-15 | 6.65e-14 | 4/5 | 4/5 |
| network | 0.000397 | 0.000744 | 0.00252 | 1.74e-05 | 100 | 7.85e-05 | 0.00124 | 0/5 | 4/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 13.8 | 13.8 | 100000 |
| network | 1.3 | 0.000164 | 10.5 | 11.5 | 100000 |

- original: `(((x * x) * (-1 + x)) - (((1 - (x / 20)) * (x ** 3)) - 3))`
- network: `((-5.09225 + ((x + (x ** 2.4886)) + (-154.663 / ((14.2717 * x) - (-56.9822 + x))))) * ((0.0375228 + (x ** 1.23313)) * (0.122771 + (-0.496042 / x))))`

![Functions](plots/poly_quartic_noise0_functions.svg)
![Errors](plots/poly_quartic_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.527 | 1.09 | 4.04 | 0.0158 | 99.5 | 0.0315 | 1.82 | 0/5 | 1/5 |
| network | 0.508 | 0.989 | 3.44 | 0.0179 | 99.5 | 0.0215 | 1.65 | 0/5 | 1/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 20.4 | 20.4 | 100000 |
| network | 1.47 | 0.000153 | 10.3 | 12.4 | 100000 |

- original: `(((-0.934235 + (x ** 0.00020525)) * (x ** 3.86918)) - ((-2.98654 + (x ** 2.05483)) * 1.00228))`
- network: `(2.8965 + (((x - 4.45897) * (0.29029 * x)) * ((1.11636 ** x) * (x - 0.253469))))`

![Functions](plots/poly_quartic_noise0.01_functions.svg)
![Errors](plots/poly_quartic_noise0.01_errors.svg)

## logistic_times_x

True function: `((2 * x) / (1 + (10 * exp((-1 * x)))))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 2.01e-13 | 2.72e-13 | 5.4e-13 | 2.06e-14 | 100 | 1.19e-13 | 4.26e-13 | 5/5 | 5/5 |
| network | 1.77e-05 | 2.14e-05 | 4.25e-05 | 5.88e-06 | 100 | 1.14e-05 | 3.38e-05 | 0/5 | 3/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 15.2 | 15.2 | 100000 |
| network | 0.492 | 0.000146 | 10.1 | 10.5 | 100000 |

- original: `(-1.31569e-13 + ((0.2 * x) / (0.1 + exp((-1 * x)))))`
- network: `(((x - (((((x / 15.9163) - 0.628825) * (x - ((x * -0.375009) * (-0.306976 * x)))) * x) * (x - 0.951215))) * 0.490369) + -0.0753878)`

![Functions](plots/logistic_times_x_noise0_functions.svg)
![Errors](plots/logistic_times_x_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.206 | 0.428 | 1.51 | 0.0186 | 98.6 | 0.0101 | 0.716 | 0/5 | 0/5 |
| network | 0.195 | 0.4 | 1.45 | 0.0183 | 98.7 | 0.0261 | 0.669 | 0/5 | 0/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 11.3 | 11.3 | 100000 |
| network | 1.49 | 0.000238 | 10.5 | 14.4 | 100000 |

- original: `(exp((-5.8429 / exp((0.480586 * x)))) * 15.9003)`
- network: `((x + (x * -1.20212)) / (-0.100403 - exp(log(exp((-0.989005 * x))))))`

![Functions](plots/logistic_times_x_noise0.01_functions.svg)
![Errors](plots/logistic_times_x_noise0.01_errors.svg)

## logistic_peak

True function: `((x * x) / (1 + (0.05 * exp((1.3 * x)))))`

### Noise 0

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.0157 | 0.0217 | 0.0402 | 0.0607 | 99.4 | 0.00158 | 0.0336 | 1/5 | 1/5 |
| network | 0.0103 | 0.0132 | 0.0264 | 0.0245 | 99.6 | 0.0109 | 0.0165 | 1/5 | 1/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.7 | 10.7 | 100000 |
| network | 1.02 | 0.000171 | 10.2 | 11.2 | 100000 |

- original: `(x / ((((0.0417993 * (x ** 2.77327)) + 1.14723) ** (x ** 0.515024)) / x))`
- network: `(3.09426 / (exp((x - 3.60895)) + ((3.81408 / (1.06677 / (0.183181 + exp((-1.79254 * x))))) / (x * 0.345141))))`

![Functions](plots/logistic_peak_noise0_functions.svg)
![Errors](plots/logistic_peak_noise0_errors.svg)

### Noise 0.01

| Pipeline | MAE | RMSE | Max error | Relative error | Accuracy % | RMSE inside | RMSE beyond | Exact | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.0173 | 0.0241 | 0.0441 | 0.0743 | 99.4 | 0.0113 | 0.0384 | 0/5 | 1/5 |
| network | 0.0104 | 0.0141 | 0.0264 | 0.0446 | 99.6 | 0.00864 | 0.0226 | 0/5 | 0/5 |

| Pipeline | Training s | Prediction s | Search s | Total s | Evaluations |
|---|---|---|---|---|---|
| original | 0 | 0 | 10.2 | 10.2 | 100000 |
| network | 1.38 | 0.000209 | 10.3 | 11.7 | 100000 |

- original: `(2.94629 / (exp((x - 3.65882)) + ((4.18895 / (1.61175 / (0.191938 + exp((-1.76297 * x))))) / (x * 0.275815))))`
- network: `(3.11911 / (exp((x - 3.60112)) + ((3.80967 / (1.12526 / (0.185846 + exp((-1.78641 * x))))) / (x * 0.3284))))`

![Functions](plots/logistic_peak_noise0.01_functions.svg)
![Errors](plots/logistic_peak_noise0.01_errors.svg)
