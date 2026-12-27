# Literature review

What already exists around the ideas of this project. Conclusions are in the [novelty assessment](novelty-assessment.md).

**Short version:** every single idea of this project has close earlier work. The nearest method, NestyNet-SR (2026), already combines a network trained with second-order steps, exact second derivatives, a parity test and symbolic search.

## How the search was done

- About 25 web searches on the topics below, plus the arXiv and Crossref catalogues for every record listed here.
- **Depth of reading** is marked for each paper: **T** = relevant passages of the full text, **A** = abstract and catalogue record, **S** = only a summary from a search or a conference page.
- **Status:** *reviewed* = journal or conference, *preprint* = not reviewed as far as the records show.
- Limits: no paid databases, English only, no full reading of any paper from start to end. "Not found" means not found by this search.

## A. A network between the data and the formula

| Paper | Status, reading | What it does | Difference from this project | Overlap |
|---|---|---|---|---|
| Udrescu, Tegmark. *AI Feynman: a Physics-Inspired Method for Symbolic Regression.* 2020. Science Advances 6, eaay2631. [arXiv:1905.11481](https://arxiv.org/abs/1905.11481) | reviewed, A | Fits a network to the data and uses it to find translation, rotation and scaling symmetry and separability, which split the problem | Several inputs; the network finds structure and does not replace the data | High |
| Udrescu et al. *AI Feynman 2.0: Pareto-optimal symbolic regression exploiting graph modularity.* 2020. NeurIPS. [arXiv:2006.10782](https://arxiv.org/abs/2006.10782) | reviewed, A | Finds modular structure from the **gradient** of the fitted network | Same | High |
| Cranmer et al. *Discovering Symbolic Models from Deep Learning with Inductive Biases.* 2020. NeurIPS. [arXiv:2006.11287](https://arxiv.org/abs/2006.11287) | reviewed, A | Trains a graph network, then runs symbolic regression on its parts | Structured network, many inputs | High |
| Dhar, Fong, Motani. *Teaching the Teacher: The Role of Teacher-Student Smoothness Alignment in Genetic Programming-based Symbolic Distillation.* 2026. GECCO. [arXiv:2507.22767](https://arxiv.org/abs/2507.22767), [doi](https://doi.org/10.1145/3795095.3805148) | reviewed, T | Network first, genetic programming on its output second. A **smoothness penalty on the network** (Jacobian or Lipschitz) gives better formulas; 50 trials per dataset, gplearn and PySR | Penalizes f', not f''. Real datasets, so R² and not recovery of a known law. Baseline is an unpenalized network, not raw data | **Very high** |
| Ibata et al. *NestyNet. III. Symbolic Regression from Analytic Neural Surrogates.* 2026. [arXiv:2608.21051](https://arxiv.org/abs/2608.21051) | preprint, T | Surrogate network with exact first and second derivatives, trained with Levenberg-Marquardt; tests for separability, scaling, saturation and **parity by reflection**; some of these hints decide which rewrite rules run. Reports structural recovery on AI Feynman with noise up to 10% | Far more complete. No population per hypothesis and no budget question | **Very high** |
| Boddupalli, Matchen, Moehlis. *Symbolic Regression via Neural Networks.* 2023. Chaos 33, 083150. [doi](https://doi.org/10.1063/5.0134464) | reviewed, A | Fits a network to noisy derivative data of a dynamical system, then a short model | Differential equations | Medium |
| Qiu, Liu, Yao. *Neural Symbolic Regression of Complex Network Dynamics.* 2024. [arXiv:2410.11185](https://arxiv.org/abs/2410.11185) | preprint, S | A neural model denoises and interpolates, then a genetic search runs | Network dynamics | Medium |
| Yu, Lu, Lai. *FePySR: A Neural Feature Extraction Framework for Efficient and Scalable Symbolic Regression.* 2026. [arXiv:2605.12704](https://arxiv.org/abs/2605.12704) | preprint, T | A network proposes features, PySR searches with them | Features are formulas, not derivatives | Medium |
| Sahoo, Lampert, Martius. *Learning Equations for Extrapolation and Control.* 2018. ICML. [arXiv:1806.07259](https://arxiv.org/abs/1806.07259) | reviewed, A | The network itself is the formula | No separate search | Low |
| Cranmer. *Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl.* 2023. [arXiv:2305.01582](https://arxiv.org/abs/2305.01582) | preprint, source code read | Has a `denoise` option: a Gaussian process smooths the data **before** the search. Constants fitted with BFGS | Smoothing before search is a switch in a standard tool | High |

## B. Derivatives and mathematical properties

Four different uses. They are not interchangeable.

### B1. Derivatives as information about structure

| Paper | Status, reading | What it does | Overlap |
|---|---|---|---|
| Schmidt, Lipson. *Distilling Free-Form Natural Laws from Experimental Data.* 2009. Science. [doi](https://doi.org/10.1126/science.1165893) | reviewed, S | Scores formulas by how well their partial derivatives match those estimated from data | **High** |
| Ying et al. *A neural symbolic model for space physics* (PhyE2E). 2025. Nature Machine Intelligence. [doi](https://doi.org/10.1038/s42256-025-01126-3), [arXiv:2503.07994](https://arxiv.org/abs/2503.07994) | reviewed, T | Uses the **second derivatives of a fitted network** to see which inputs interact, splits the problem, then searches | **Very high** for the idea, several inputs only |
| Batley et al. *An explainable artificial intelligence framework enabled by a separable neural architecture* (preprint title: *Explainable Hierarchical Deep Learning Neural Networks (Ex-HiDeNN)*, [arXiv:2507.05498](https://arxiv.org/abs/2507.05498)). 2025. Computational Mechanics. [doi](https://doi.org/10.1007/s00466-025-02719-w) | reviewed, S | A score from second derivatives tells how separable a function is, then PySR | High |
| Khoo, Low, Bressan. *A Comparative Evaluation of Additive Separability Tests for Physics-Informed Machine Learning.* 2023. [doi](https://doi.org/10.1007/978-3-031-48316-5_13) | reviewed, S | Compares ways to compute mixed second derivatives of a surrogate | Medium |
| Li et al. *GenSR: Symbolic Regression Based in Equation Generative Space.* 2026. [arXiv:2602.20557](https://arxiv.org/abs/2602.20557) | preprint, T | Among other things, classifies data into function families (0.85 accuracy on its own task) with a learned code | Medium: same goal as our fingerprint |

### B2. Derivatives to limit or smooth a learned function

| Paper | Status, reading | What it does | Overlap |
|---|---|---|---|
| Reinsch. *Smoothing by spline functions.* 1967. Numerische Mathematik. [doi](https://doi.org/10.1007/BF02162161) | reviewed, A | The smoothing spline: a penalty on f'' | **Same principle** |
| Bishop. *Curvature-driven smoothing: a learning algorithm for feedforward networks.* 1993. IEEE Transactions on Neural Networks. [doi](https://doi.org/10.1109/72.248466) | reviewed, A | A penalty on the **second derivative of a network** | **Same idea, 1993** |
| Heiss, Teichmann, Wutte. *How Implicit Regularization of ReLU Neural Networks Characterizes the Learned Function – Part I: the 1-D Case of Two Layers with Random First Layer.* 2019. [arXiv:1911.02903](https://arxiv.org/abs/1911.02903) | preprint, A | Plain weight decay already acts like a penalty on f'' for a class of one-input networks | High: predicts little gain from adding one |
| Bagrow. *KANs need curvature: penalties for compositional smoothness.* 2026. [arXiv:2605.02190](https://arxiv.org/abs/2605.02190) | preprint, A | A curvature penalty makes the parts of a Kolmogorov-Arnold network easier to read | Medium |
| Kronberger et al. *Shape-Constrained Symbolic Regression: Improving Extrapolation with Prior Knowledge.* 2022. Evolutionary Computation. [doi](https://doi.org/10.1162/evco_a_00294) | reviewed, A | Limits on a formula and its derivatives that are **known in advance** | Medium: our constraints layer |

### B3. Matching derivatives

| Paper | Status, reading | What it does | Overlap |
|---|---|---|---|
| Czarnecki et al. *Sobolev Training for Neural Networks.* 2017. NeurIPS. [arXiv:1706.04859](https://arxiv.org/abs/1706.04859) | reviewed, A | Trains a network on values and **true** derivatives | Medium |
| Fong, Wongso, Motani. *Rethinking Symbolic Regression: Morphology and Adaptability in the Context of Evolutionary Algorithms.* 2023. ICLR. [page](https://iclr.cc/virtual/2023/poster/10765) | reviewed, S | Switches the fitness between value error and **error against derivatives estimated from the data**; warns that noisy derivatives can be overfitted | **Very high** for our derivative-matching idea |
| Behmer et al. *Symbolic Regression Diagnostics of 1D Lyman Alpha Forest Emulator.* 2026. [arXiv:2611.31450](https://arxiv.org/abs/2611.31450) | preprint, T | Adds the slope of a Gaussian-process emulator to the PySR loss. Close values did not guarantee close slopes; the extra term helped for 9 of 11 parameters | **Very high** |
| Wang et al. *Not Every Term Adds New Structure: Sobolev Novelty for Symbolic Regression.* 2026. [arXiv:2609.32597](https://arxiv.org/abs/2609.32597) | preprint, A | Judges each term by its values and slopes | Medium |
| Roberts, Grethel, Yang. *Implicit Symbolic Regression via Probabilistic Fitness.* 2024. GECCO Companion. [doi](https://doi.org/10.1145/3638530.3654357) | reviewed, S | Argues that derivative-based fitness is a problem for small, noisy data | High, as a warning |

Differential equations are a neighboring field where derivatives of noisy data are unavoidable: Brunton, Proctor, Kutz, *Discovering governing equations from data by sparse identification of nonlinear dynamical systems* (SINDy), 2016, PNAS ([doi](https://doi.org/10.1073/pnas.1517384113)); Both et al., *DeepMoD: Deep learning for Model Discovery in noisy data*, 2021, Journal of Computational Physics ([doi](https://doi.org/10.1016/j.jcp.2020.109985)); Chen, Liu, Sun, *Physics-informed learning of governing equations from scarce data*, 2021, Nature Communications ([doi](https://doi.org/10.1038/s41467-021-26434-1)); Wentz, Doostan, *Derivative-based SINDy (DSINDy): Addressing the challenge of discovering governing equations from noisy data*, 2023, Computer Methods in Applied Mechanics and Engineering ([doi](https://doi.org/10.1016/j.cma.2023.116096)); Hsin et al., *Symbolic Regression on Sparse and Noisy Data with Gaussian Processes*, 2025, American Control Conference ([doi](https://doi.org/10.23919/ACC63710.2025.11107978)). All reviewed, read as abstracts.

### B4. Second-order optimization

| Paper | Status, reading | What it does | Overlap |
|---|---|---|---|
| Hagan, Menhaj. *Training feedforward networks with the Marquardt algorithm.* 1994. IEEE Transactions on Neural Networks. [doi](https://doi.org/10.1109/72.329697) | reviewed, A | Damped Gauss-Newton for small networks | **Same method, 1994** |
| Ibata et al. *NestyNet. I. Physics Functions Are Hard to Fit with Neural Networks: A Framework for Accurate Surrogates and Analytic Derivatives.* 2026. [arXiv:2608.05862](https://arxiv.org/abs/2608.05862) | preprint, A | A new network with Levenberg-Marquardt; median error thousands of times lower than Adam networks on AI Feynman | **Very high** for B1 |
| Wang, Taylor, Bala. *Exploiting the Power of Levenberg-Marquardt Optimizer with Anomaly Detection in Time Series.* 2021. [arXiv:2111.06060](https://arxiv.org/abs/2111.06060) | preprint, A | Levenberg-Marquardt is strong for up to a few hundred weights | High |
| Kommenda et al. *Parameter identification for symbolic regression using nonlinear least squares.* 2019 (online). Genetic Programming and Evolvable Machines. [doi](https://doi.org/10.1007/s10710-019-09371-3) | reviewed, A | The same step for the constants of formulas, as this project does | Same method |
| dos Reis, Caminha, Penna. *Benchmarking symbolic regression constant optimization schemes.* 2024. [arXiv:2412.02126](https://arxiv.org/abs/2412.02126) | preprint, A | Compares ways to fit constants | Medium |

### Parity

- NestyNet-SR tests reflection about the middle of each input (above).
- Chen, He, Lal, Zaz. *Machine Learning Etudes in Conformal Field Theories.* 2020. [arXiv:2006.16114](https://arxiv.org/abs/2006.16114) (preprint, S) trains a network to tell even from odd functions.
- Gonzalez. *Integrating prior knowledge in equation discovery: Interpretable symmetry-informed neural networks and symbolic regression via characteristic curves.* 2026. [arXiv:2601.21720](https://arxiv.org/abs/2601.21720) (preprint, S) builds known parity into the model.

## C. LLM guidance and budgets

| Paper | Status, reading | What it does | Difference | Overlap |
|---|---|---|---|---|
| Voigt et al. *HybridSR: Efficiently Guiding Search-based Symbolic Regression.* 2026. [arXiv:2612.12051](https://arxiv.org/abs/2612.12051) | preprint, T | An **LLM decides which of six searches runs, for how long, and from where**. It directs the search instead of writing the formula. Compared with fixed portfolios | Arms are search methods, not hypotheses about the law | **Very high** |
| Xie et al. *Language models guide symbolic equation discovery by controlling search* (LLM-PySR). 2026. [arXiv:2607.04156](https://arxiv.org/abs/2607.04156) | preprint, T | The LLM sets variables, operators and search depth; numbers alone decide which formula survives | One search at a time | **Very high** |
| Abhyankar et al. *LLM-ACES: Closed-Loop Discovery of Dynamical Systems with LLM-Guided Adaptive Search.* 2026. NeurIPS (per its arXiv record). [arXiv:2606.25039](https://arxiv.org/abs/2606.25039) | reviewed, T | An LLM chooses operator sets; the ablation replaces it with a **bandit** | Differential equations | High |
| Cemri et al. *AdaEvolve: Adaptive LLM Driven Zeroth-Order Optimization.* 2026. [arXiv:2602.20133](https://arxiv.org/abs/2602.20133) | preprint, T | A bandit sends budget to the more productive of several populations | Programs, not formulas | High: our softmax idea |
| Xing et al. *Compute Allocation for Self-Evolving LLMs: From Depth-Breadth to Multi-Armed Bandits* (BaSE). 2026. [arXiv:2605.29268](https://arxiv.org/abs/2605.29268) | preprint, T | A bandit splits a fixed number of LLM calls between parallel runs | Same | High |
| Pang et al. *Deliberate Evolution: Agentic Reasoning for Sample-Efficient Symbolic Regression with LLMs.* 2026. ICML. [arXiv:2606.04360](https://arxiv.org/abs/2606.04360) | reviewed, S | Reads patterns in the errors and adapts which operator is used | The LLM writes candidates | High: our residual patterns |
| Shojaee et al. *LLM-SR: Scientific Equation Discovery via Programming with Large Language Models.* 2025. ICLR. [arXiv:2404.18400](https://arxiv.org/abs/2404.18400) | reviewed, A | The LLM writes equation skeletons | The LLM is the author | Medium |
| Grayeli et al. *Symbolic Regression with a Learned Concept Library* (LaSR). 2024. NeurIPS. [arXiv:2409.09359](https://arxiv.org/abs/2409.09359) | reviewed, A | LLM concepts steer PySR | | Medium |

## D. Search, benchmarks and limits

- La Cava et al. *Contemporary Symbolic Regression Methods and their Relative Performance* (SRBench). 2021. NeurIPS Datasets and Benchmarks. [arXiv:2107.14351](https://arxiv.org/abs/2107.14351). Reviewed, A. Reports accuracy on real data and recovery of known formulas.
- Kahlmeyer et al. *ERBench: A Benchmark and Testsuite for Equation Discovery Algorithms.* 2026. [arXiv:2606.09276](https://arxiv.org/abs/2606.09276). Preprint, A. Separates accuracy from recovery as two dimensions.
- Shojaee et al. *LLM-SRBench: A New Benchmark for Scientific Equation Discovery with Large Language Models.* 2025. ICML. [arXiv:2504.10415](https://arxiv.org/abs/2504.10415). Reviewed, A. Benchmark against memorized formulas.
- Petersen et al. *Deep symbolic regression: Recovering mathematical expressions from data via risk-seeking policy gradients.* 2021. ICLR. [arXiv:1912.04871](https://arxiv.org/abs/1912.04871). Reviewed, A.
- Towfighi. *Symbolic regression by uniform random global search.* 2019. [arXiv:1906.07848](https://arxiv.org/abs/1906.07848). Preprint, S. Random search competes with genetic programming.
- Kronberger et al. *The Inefficiency of Genetic Programming for Symbolic Regression.* 2024. PPSN. [doi](https://doi.org/10.1007/978-3-031-70055-2_17). Reviewed, S. Genetic programming often visits the same formulas again.
- Bartlett, Desmond, Ferreira. *Exhaustive Symbolic Regression.* 2023. IEEE Transactions on Evolutionary Computation. [doi](https://doi.org/10.1109/TEVC.2023.3280250). Reviewed, A.
- Fajardo-Fontiveros et al. *Fundamental limits to learning closed-form mathematical models from data.* 2023. Nature Communications. [doi](https://doi.org/10.1038/s41467-023-36657-z). Reviewed, A. Above some noise level **no method** can identify the true formula.
- Dong, Zhong. *Recent Advances in Symbolic Regression.* 2025. ACM Computing Surveys. [doi](https://doi.org/10.1145/3735634). Reviewed, record only.

## Comparison matrix

"Not reported" means: not stated in the parts that were read.

| Method | Input | Neural network | Derivatives | Properties | Search | Optimization | Noise | Evaluation | Relevance |
|---|---|---|---|---|---|---|---|---|---|
| **This project** | Values, one input | Small, optional, before the search | f', f'' for a fingerprint; tested as penalty and for symmetry | Parity, smoothness, shape | Five genetic populations, shared budget | Least squares for constants; Adam, Gauss-Newton, Newton compared for the network | 1–10%, smoothing | Closeness and recovery, separate | – |
| NestyNet-SR | Values | Surrogate | First and second, exact | Separability, scaling, parity, saturation, units | Rewrite rules, templates, factorized search | Levenberg-Marquardt, L-BFGS | Up to 10%, statistical acceptance | Structural recovery | Closest overall |
| PhyE2E | Values, units | Oracle network, transformer | Second, for splitting | Interaction between inputs, units | Transformer, tree search, genetic | Not reported | Not reported | Recovery and accuracy | Closest for f'' |
| Dhar et al. | Values | Teacher | First, as penalty | Smoothness | Genetic (gplearn, PySR) | Not reported | Real data | R² | Closest for smoothness |
| Behmer et al. | Emulator values and slopes | None (Gaussian process) | First, in the loss | – | PySR | PySR default | Emulator output | Accuracy and slope agreement | Closest for matching |
| Fong et al. | Values | Language model for tree shapes | Estimated from data, in the fitness | – | Evolutionary | Not reported | Noise discussed | Not reported | Closest for matching |
| AI Feynman 2.0 | Values | Fitted network | First | Symmetry, modularity | Recursive, brute force | Not reported | Not reported | Recovery | High |
| PySR | Values | Optional | Custom loss possible | Units | Genetic, islands | BFGS for constants | Optional Gaussian process | Both | Baseline |
| SINDy | States and derivatives | None | First, in time | Sparsity | Sparse regression | Least squares | Not reported | Coefficients | Low |
| HybridSR | Values | LLM as controller | Not reported | – | Six strategies | Not reported | Not reported | Recovery | Closest for budget |
| LLM-PySR | Values, context | LLM as controller | Not reported | – | PySR | PySR default | One real dataset | Accuracy, complexity, cost | Closest for control |
| AdaEvolve | Task score | LLM as mutation | None | – | Islands with a bandit | – | – | Task score | Closest for allocation |
