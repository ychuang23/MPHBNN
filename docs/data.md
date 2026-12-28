# Input files and metrics for v1.0.0

[Overview](../README.md) · [Training guide](training.md)

Run `python -m stressbench demo --out runs/template` in a fresh directory to generate editable, fictional inputs under `runs/template/input`. For the full workflow with your own data, supply two training tables, a query table and a material configuration.

## Files by command

| Command | Reads | Produces |
| --- | --- | --- |
| `train` | `low.csv` and `high.csv` in `--input` | A numeric baseline checkpoint at `--out` |
| `bayes` | `high.csv`, `query.csv` and the `--features` checkpoint | A prediction CSV at `--out` and optional JSON at `--run-info` |
| `evaluate` | `parameters.json`, `cases.csv` and `networks.npz` | Error, interval and prediction tables in the `--out` directory |

Use `--cases` and `--networks` to point `evaluate` to a different prediction CSV or baseline checkpoint. Evaluation reads the saved MPHBNN predictions and computes the six other models. It needs only the three evaluation inputs. The optional Bayesian run record contains settings and model-selection information, with no learned weights.

## Tables

Use UTF-8 CSV with exactly the headers below, in the order shown. Numeric fields require finite values and decimal points. Omit thousands separators. Use dimensionless strain, positive strain rate in s⁻¹, absolute temperature in K and stress in MPa.

| File | Columns in order |
| --- | --- |
| `low.csv` and `high.csv` | `strain,rate_s,temperature_k,stress_mpa` |
| `query.csv` | `case_id,strain,rate_s,temperature_k,stress_mpa` |
| `cases.csv` from `bayes` | `case_id,strain,rate_s,temperature_k,stress_mpa,mphbnn_mpa,predictive_std_mpa,epistemic_std_mpa,aleatoric_std_mpa` |

Keep held-out observations out of both training tables. `query.csv` includes the measured target for scoring. Only strain, rate and temperature enter the prediction. Use the same high-fidelity training table when fitting the baseline and Bayesian stages.

A case ID starts with an ASCII letter or digit and may also contain periods, underscores and hyphens. The physical inputs come from the numeric columns. Each ID groups a single rate and temperature. The reader groups cases in the order they first appear and preserves row order within each case.

`mphbnn_mpa` is the predicted mean. Enter **standard deviations** in the three uncertainty columns. The total predictive standard deviation is the square root of the sum of the two component variances. All three values must be nonnegative. For external predictions, the last two columns may be omitted together. When they are present, the plot shows an inner epistemic band and an outer predictive interval. Coverage uses the outer interval.

## Configuration

`parameters.json` has exactly two top-level fields. Use the fictional configuration from `demo` as a template and replace every material value and case entry with your own.

| Field | Meaning |
| --- | --- |
| `material` | An object containing all scalar coefficients listed below |
| `modulus_mpa` | One positive initial modulus in MPa for each case ID, with exactly the same set of keys as the prediction table |

For JC-W and Poly, use the initial modulus measured for the loading condition. Cases at the same temperature can have distinct values. This direct lookup assumes no continuous rate law for Young's modulus. These moduli enter the constitutive comparison only.

Let $\epsilon$ be strain, $r$ strain rate, $T$ temperature, $L=\ln(r/r_0)$ and $\theta=(T-T_r)/(T_m-T_r)$. The modulus ratio is $R=(E/E_0)(1+\nu_0)/(1+\nu)$, with $E$ taken from the case mapping.

| Model | Expression inside the physical domain |
| --- | --- |
| JC | $(a+b\epsilon^n)(1+cL)(1-\theta^m)$ |
| JC-W | $(a+b\epsilon^n)(1+cL)\sqrt{R(1-\theta)}$ |
| JC-ZA | $(a_z+b_z\epsilon^{n_z})\exp[T(c_{4z}L-c_{3z})]$ |
| Poly | $(a+b\epsilon^n)[1+c_{3p}(T/T_r)\tanh(c_{4p}L)]\sqrt{R(1-\theta)}$ |

- Use `a,b,n,c,m` for the base law, `za_a,za_b,za_n,za_c3,za_c4` for JC-ZA and `poly_c3,poly_c4` for Poly.
- `rate_ref,temp_ref,temp_melt` specify $r_0,T_r,T_m$. Use positive references, $T_m>T_r$ and $m>0$.
- `modulus_ref,nu_ref,nu` specify $E_0,\nu_0,\nu$. Use a positive reference modulus in MPa and Poisson ratios greater than $-1$.

[The constitutive implementation](../stressbench/constitutive.py) bounds the JC thermal coordinate between 0 and 1 and guards logarithms, powers and square roots. Evaluate coefficients within their calibration range.

## Neural network inputs

Each fidelity uses its own training means and population standard deviations for Z-scores. The frozen low-fidelity network receives inputs in its own coordinates. MFNN places its standardized output before the three standardized high-fidelity inputs, then adds the linear and nonlinear responses. MPHBNN appends that same output after the three inputs. Each high-fidelity prediction is converted back to MPa.

The [checkpoint loader](../stressbench/networks.py) disables pickle and checks numeric types, shapes, finiteness and scales. Legacy files that use batch normalization support evaluation only. Run `train` to produce a checkpoint with both sets of training statistics for `bayes`.

## Metrics

Each condition has equal weight in the reported means, regardless of the number of observations. Compute MAE and RMSE within each case before averaging across cases. A pooled RMSE answers a different question.

| Output | Contents |
| --- | --- |
| `metrics_by_case.csv` | Observations, MAE and RMSE for each model and case |
| `metrics_summary.csv` | Means and population standard deviations of the per-case errors for each model |
| `coverage.csv` | Nominal level and observed coverage as fractions, plus mean **half-width** in MPa for each condition |
| `interval_diagnostics.csv` | Mean, median, 95th percentile and maximum **full width** in MPa, mean interval score, counts below and above the interval, and count of negative lower endpoints |
| `predictions.csv` | Observed stress, predictions from all models, MPHBNN predictive standard deviation, half-width and endpoints |

The [pointwise prediction interval](../stressbench/intervals.py) for a future stress observation uses a Gaussian approximation with nominal level $p=0.99$ and total standard deviation $\sigma$ from `predictive_std_mpa`.

$$
z=\Phi^{-1}((1+p)/2),\qquad L=\mu-z\sigma,\qquad U=\mu+z\sigma.
$$

The endpoints remain unclipped. Empirical coverage (POC) is the fraction of observed stresses satisfying $L\le y\le U$ within a case. The console reports the arithmetic mean of these fractions. The nominal level specifies how the interval is constructed. Actual coverage can differ, and the interval gives no simultaneous guarantee for a whole curve.

Full width is $U-L$. With $\alpha=1-p$, the central interval score in MPa is

$$
(U-L) + \frac{2}{\alpha}\left[\max(L-y,0)+\max(y-U,0)\right].
$$

At a fixed nominal level, a lower score favors a narrower interval with smaller misses. Read coverage, width and score together.

### Optional accuracy checks

Pass `--limits limits.csv` to `evaluate` with header `case_id,mae_mpa,rmse_mpa` and exactly one row per test case. Each limit must be finite and nonnegative. The command compares unrounded errors and writes signed differences (measured minus limit) to `limits_check.csv`.

- `--limit-scope case` is the default. Both MPHBNN errors must meet the bounds for every condition.
- `--limit-scope mean` compares the mean case MAE and mean case RMSE with the corresponding means of the limits. It also writes `limits_mean.csv`. Individual cases can exceed their limits even when the means pass.

A failed check returns a nonzero exit status. Limits affect reporting only. Coverage and interval width remain separate metrics.

For a numerical regression check, `--reference` expects the header of `metrics_summary.csv` and one row per model. All four error statistics must agree to within 0.001 MPa, with matching case counts. Inspect `metrics_by_case.csv` and the original inputs when checking data alignment.
