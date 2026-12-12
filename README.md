# Forecasting defaults from very few defaults

A **simulated case study** from a Quant Researcher's point of view, working for a consulting client. The client wants a default model but has only about 36 defaults in 3,000 loans. All data is synthetic.

![Model comparison and precision of the default rate](forecast_few_defaults.png)

## Setup
- 3,000 training loans, 10 features, true default rate 1.20%, 300 repeated trainings (seed 42)
- Only 2 of the 10 features truly matter; the other 8 are noise
- Models are scored on a fresh population of 200,000 loans that was never used for fitting
- Models: base rate only; logistic regression on 2 features chosen in advance; logistic regression on all 10 features with a weak and a strong penalty

## Results
| Model | Out-of-sample log loss vs base rate | AUC | Portfolio default-rate error |
|---|---|---|---|
| Base rate only | 0.0% | 0.500 | 13.1% |
| 2 features | -11.0% | 0.786 | 12.9% |
| All 10, weak penalty | -8.8% | 0.766 | 12.9% |
| All 10, strong penalty | -8.8% | 0.766 | 12.8% |

Training data held 36 defaults on average (10th to 90th percentile: 29 to 44). Every model beat the base rate in every run. The 2-feature model was best.

## How uncertain is the answer?
| Defaults observed | 36 | 100 | 270 | 600 |
|---|---|---|---|---|
| 90% interval, ± % of the estimate | 27% | 16% | 10% | 7% |

A Jeffreys 90% interval for the portfolio default rate covered the true rate in 91% of repetitions. The portfolio-level error is about 13% whichever model is used, because it is limited by the number of defaults, not the model.

## Recommendation
1. Use a simple, transparent model with features chosen on economic grounds.
2. Report the forecast with its interval, not a single number.
3. Propose a data plan: more history, more portfolios or external data, until the interval is acceptable.

## Run it
```bash
pip install -r requirements.txt
python forecast_few_defaults_sim.py
```

## Limits
The 2 features were known to be the right ones, which flatters the simple model. In real work they must be chosen without that knowledge. Independent standard-normal features, a stable default rate over time, and a logistic data generator are all assumptions. Real defaults depend on the economic cycle.

## Possible extensions
Wrong feature choice, a changing default rate, a Bayesian model with informative priors, pooling with external data.

*For learning purposes, not financial advice.*
