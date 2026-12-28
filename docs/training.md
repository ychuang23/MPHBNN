# Training MPHBNN v1.0.0

[Overview](../README.md) · [Input files and metrics](data.md)

`train` fits the DNN and MFNN baselines. `bayes` reuses the frozen low-fidelity network from that checkpoint, fits one Bayesian high-fidelity network and exports predictions. `evaluate` compares the saved predictions with the two neural baselines and four constitutive laws.

## Environment

Run the commands from the repository root in a fresh Python environment. The package requires Python 3.9 or later. For the deterministic stages alone, install `python -m pip install ".[train]"`.

The Bayesian stage uses the heteroscedastic likelihood and curvature routines from the [research versions of ASDL and Laplace](https://github.com/aleximmer/heteroscedastic-nn/tree/95f0befe85fa73ce46beee894bfb62607782e8fd). For the complete workflow, the following example uses Python 3.9 and a separate checkout for those packages. Choose an unused sibling directory for the checkout.

```bash
python -m pip install numpy==1.26.4 torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0
python -m pip install .
git clone https://github.com/aleximmer/heteroscedastic-nn.git ../stressbench-deps
git -C ../stressbench-deps checkout 95f0befe85fa73ce46beee894bfb62607782e8fd
python -m pip install ../stressbench-deps/dependencies/asdl ../stressbench-deps/dependencies/laplace
```

## Short CPU run on synthetic data

Use a fresh output directory. The demo generates fictional data, material coefficients and placeholder predictions. The last command uses the newly fitted checkpoint and predictions. The short schedule checks the workflow only.

```bash
python -m stressbench demo --out runs/quick
python -m stressbench train --input runs/quick/input --out runs/quick/fit.npz --epochs 3 --batch-size 64
python -m stressbench bayes --input runs/quick/input --features runs/quick/fit.npz --out runs/quick/cases.csv --run-info runs/quick/run.json --epochs 10 --burn-in 5 --frequency 5 --hypersteps 2 --samples 16 --batch-size 64
python -m stressbench evaluate --input runs/quick/input --networks runs/quick/fit.npz --cases runs/quick/cases.csv --out runs/quick/evaluation
```

Check `metrics_by_case.csv` for errors, `coverage.csv` for observed coverage and `interval_diagnostics.csv` for full widths. The [metrics guide](data.md#metrics) explains how to read these files.

## Training with your own data

For your own data, prepare `low.csv`, `high.csv`, `query.csv` and `parameters.json` in a directory such as `my-input`. Follow the [data contract](data.md). Keep all rows of a held-out condition together. Use training or validation data to choose hyperparameters before evaluating test conditions.

These commands show the full v1.0.0 settings explicitly. Give each new fit fresh output paths.

```bash
python -m stressbench train --input my-input --out runs/fit.npz --epochs 25000 --batch-size 256 --rho 1e-4 --seed 42
python -m stressbench bayes --input my-input --features runs/fit.npz --out runs/cases.csv --run-info runs/run.json --epochs 25000 --batch-size 256 --burn-in 10000 --frequency 50 --hypersteps 50 --seed 711 --prior-fan-in-divisor 1.1428571428571428 --evidence-lr 0.05 --evidence-lr-min 0.05 --cached-evidence --cpu-posterior --inference sampled --samples 128
python -m stressbench evaluate --input my-input --networks runs/fit.npz --cases runs/cases.csv --out runs/evaluation
```

The optional `--run-info PATH` writes a JSON record of the Bayesian settings, selected epoch and training objective. It contains no weights. Keep the baseline checkpoint, data split, package versions and hardware details with the run record. The CSV contains predictions for the specified query rows. For a new query set, repeat the fitting command with new output paths.

### Paper method and release settings

The implementation follows the [paper](https://doi.org/10.1016/j.ijmecsci.2026.111146) for the model architecture, training stages, physical constraints and Laplace approximation. It uses 25,000 epochs per stage, batches of 256, 10,000 Bayesian warm-up epochs and a 50-epoch evidence update interval. The pointwise prediction interval has a nominal level of 99%.

The following **v1.0.0 default settings** provide a starting point for researchers to train and evaluate MPHBNN using their own data.


| Setting | Default and effect |
| --- | --- |
| Random seeds | `demo` and `train` use 42. `bayes` uses 711 and resets the generator before posterior sampling. |
| Initial prior precision | For a linear layer with $d$ incoming features, each weight and bias tensor starts at $d/(8/7)$. This gives 3.5 for the first layer and 28 for every subsequent layer, including the output. |
| Prior optimization | Adam optimizes one log precision per parameter tensor for 50 steps per evidence update. Both learning-rate endpoints are 0.05, giving a constant rate. |
| Evidence computation | `--cached-evidence` reuses the current KFAC spectrum for the inner optimization. |
| Final posterior | `--cpu-posterior` rebuilds the final curvature on CPU in training file order using the retained network and precisions. |
| Prediction | `--inference sampled` reuses 128 shared posterior draws across all queries. |

To change the prior initialization, pass **one** of `--prior-fan-in-divisor D` or `--prior-precision P`. The former uses $d/D$ and takes a decimal value for $D$. The latter starts every tensor at the same positive precision $P$. Each tensor then updates independently. A smaller `--evidence-lr-min` than `--evidence-lr` enables cosine decay for the prior optimizer. These options leave the network learning rate unchanged.

## Model equations

### Deterministic stages

All three stages use He-normal weights, zero biases, AdamW with weight decay $10^{-4}$ and cosine annealing. Hidden layers use ELU except in the linear branch. The stages follow Section 4.1 and Algorithm 1.

| Stage | Hidden layers | Initial learning rate | Objective |
| --- | --- | --- | --- |
| DNN | Three layers of width 32 | 0.001 | High-fidelity MSE |
| Low-fidelity network | Four layers of width 64 | 0.01 | Low-fidelity MSE weighted by $\rho=10^{-4}$ |
| MFNN correction | A linear branch of width 5 plus a nonlinear branch with six layers of width 32 | 0.001 | High-fidelity MSE |

Equation (5) is implemented sequentially. The low-fidelity network stays fixed during correction and Bayesian fitting. AdamW applies decoupled weight decay. Fit the phenomenological coefficients for the four constitutive laws separately.

### Bayesian objective

The high-fidelity network takes the three standardized physical inputs and the frozen low-fidelity response. Six width-32 ELU layers feed two outputs. Following Eqs. (18)–(21), the natural parameters, mean and variance are

$$
\eta_1=f_1,\qquad \eta_2=-\max(\operatorname{softplus}(f_2),10^{-6}),\qquad
\mu=-\frac{\eta_1}{2\eta_2},\qquad v=-\frac{1}{2\eta_2}.
$$

The floor on $|\eta_2|$ is a numerical safeguard in this implementation. For a batch of $B$ standardized targets, the completed-square form of Eq. (32) is

$$
L_{\mathrm{data}}=\frac{1}{2B}\sum_{i=1}^{B}
\left[\log(2\pi v_i)+\frac{(y_i-\mu_i)^2}{v_i}\right].
$$

The weight update uses Eq. (33) with the prior precision $\delta_j$ held fixed for each tensor $\theta_j$. The prior uses the full high-fidelity training count $N$. The data and physical losses use batch means.

$$
L_{\mathrm{total}}=L_{\mathrm{data}}+
\frac{1}{2N}\sum_j\delta_j\lVert\theta_j\rVert^2+
10L_{\mathrm{HARD}}+10L_{\mathrm{ENT}}.
$$

For Eq. (12) and Fig. 3(b), differentiate stress with respect to plastic strain **rate** $r$ at fixed strain and temperature. The derivative includes the path through the frozen low-fidelity network. For Eq. (13), assume scalar equivalent stress and plastic rate under associated J2 plastic flow. Recover stress $\hat\sigma$ and rate in physical units before checking signs.

This implementation uses the training standard deviations of stress $s_y$ and rate $s_r$ to form dimensionless penalties. Angle brackets denote the batch average.

$$
L_{\mathrm{HARD}}=\left\langle\frac{\max(-\partial\hat\sigma/\partial r,0)}{s_y/s_r}\right\rangle,
\qquad
L_{\mathrm{ENT}}=\left\langle\frac{\max(-\hat\sigma r,0)}{s_y s_r}\right\rangle.
$$

### Evidence and checkpoint selection

Adam updates the network weights with cosine decay from 0.001 to 0.00001. With the full schedule, the first Laplace fit occurs at epoch 10,001. The next fits occur at 10,050, 10,100 and every 50 epochs through 25,000. The physical losses affect the fitted mode. The posterior uses a Kronecker-factored approximation (KFAC) to generalized Gauss–Newton curvature of the Gaussian likelihood, together with the prior.

At each fit the prior optimizer maximizes the approximate log marginal likelihood. For likelihood curvature eigenvalues $h_{jk}$ of tensor $j$ and an undamped KFAC approximation with zero prior mean, the cached calculation at the current mode is

$$
\log p(y\mid\theta)-\tfrac12\sum_j\left[
\delta_j\lVert\theta_j\rVert^2+\sum_k\log(1+h_{jk}/\delta_j)\right].
$$

The cache is rebuilt after every curvature fit. Its inner reductions use double precision on CPU. Use `--no-cached-evidence` to evaluate the backend expression directly. The retained epoch minimizes the negative log marginal likelihood per training row after the inner updates. Query stresses play no role in this choice.

### Posterior prediction

For Algorithm 1 and the linearization in Section 2.4.1, let $\theta_*$ be the retained mode and $J_\mu=\nabla_\theta\mu_*(x)$ the gradient of the full conditional mean, including both natural parameters. Each posterior draw $\theta_s$ gives

$$
m_s(x)=\mu_*(x)+J_\mu^\mathsf{T}(\theta_s-\theta_*).
$$

The prediction is the sample average. The epistemic variance is the population variance of these sampled means. The observation variance is evaluated at the mode, which gives the expectation of its first-order expansion. The predictive standard deviation in MPa is $s_y\sqrt{v_{\mathrm{ep}}+v_{\mathrm{al}}}$. Only the mean receives the stress offset.

For an analytic check, `--inference kfac` computes moments of the same local Gaussian. It uses $\mu_*$ and $J_\mu^\mathsf{T}H^{-1}J_\mu$ for the mean and epistemic variance, where $H$ is the posterior precision. This mode ignores `--samples`. The Python function `predict_cases` can compare both methods with the same fitted posterior in memory.

## Optional GPU execution

Both fitting commands default to CPU. With a CUDA build of PyTorch, add `--device cuda` to each fitting command. On supported devices, `--cuda-graphs` captures the batch updates using fused AdamW for the deterministic stages and fused Adam for the Bayesian mode. The final short batch has its own capture when needed. Evidence updates run outside the graphs.

With GPU training, the default final posterior rebuild and prediction still run on CPU. Pass `--no-cpu-posterior` to use the final posterior from the training device without the extra rebuild in file order. Rounding, batch order and random draws can vary across devices and backends.

## Optional tests

Run `python -m unittest discover -s tests -v` for the base checks. In PowerShell, enable the optional training and Bayesian tests after installing their dependencies.

```powershell
$env:STRESSBENCH_TEST_TRAIN = "1"
$env:STRESSBENCH_TEST_BAYES = "1"
python -m unittest discover -s tests -v
```

Set `STRESSBENCH_TEST_CUDA=1` as well to enable CUDA tests on supported hardware. On Windows, if OpenMP runtimes conflict, set `$env:MKL_THREADING_LAYER = "SEQUENTIAL"` before starting Python.
