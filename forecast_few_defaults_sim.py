"""Simulated case: a client wants a default forecast but has very few defaults to learn from.
Which approach is safest, and how uncertain is the answer? All data is synthetic."""
import numpy as np
import matplotlib.pyplot as plt

N_LOANS, N_FEAT, REPS, SEED = 3000, 10, 300, 42
TARGET_PD = 0.012                    # true average default probability
BETA = np.zeros(N_FEAT); BETA[0], BETA[1] = 0.9, 0.7   # only 2 features truly matter
rng = np.random.default_rng(SEED)

# Fresh test population (never used for fitting) and the intercept that gives the target default rate
X_test = rng.standard_normal((200_000, N_FEAT))
lo, hi = -12.0, 0.0
for _ in range(60):
    mid = (lo + hi) / 2
    if (1 / (1 + np.exp(-(mid + X_test @ BETA)))).mean() > TARGET_PD: hi = mid
    else: lo = mid
B0 = (lo + hi) / 2
p_true = 1 / (1 + np.exp(-(B0 + X_test @ BETA)))
y_test = (rng.random(len(p_true)) < p_true).astype(float)
true_rate = p_true.mean()

def fit_logit(X, y, lam):
    """L2-penalised logistic regression by damped Newton steps; the intercept is not penalised."""
    A = np.hstack([np.ones((len(X), 1)), X]); w = np.zeros(A.shape[1])
    pen = np.r_[0, np.full(A.shape[1] - 1, lam)]
    for _ in range(50):
        p = 1 / (1 + np.exp(-A @ w))
        grad = A.T @ (p - y) + pen * w
        H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, grad)
        w -= np.clip(step, -3, 3)
        if np.abs(step).max() < 1e-8: break
    return w

def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))

def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

def auc(p, y):
    r = np.argsort(np.argsort(p)) + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

MODELS = {"Base rate only": None, "2 features": (slice(0, 2), 1.0),
          "All 10, weak penalty": (slice(0, 10), 0.1), "All 10, strong penalty": (slice(0, 10), 20.0)}
out = {m: dict(ll=[], auc=[], perr=[]) for m in MODELS}
defaults, cover, widths = [], 0, []
for _ in range(REPS):
    X = rng.standard_normal((N_LOANS, N_FEAT))
    y = (rng.random(N_LOANS) < 1 / (1 + np.exp(-(B0 + X @ BETA)))).astype(float)
    d = int(y.sum()); defaults.append(d)
    for m, cfg in MODELS.items():
        if cfg is None:
            p = np.full(len(y_test), max(d, 0.5) / N_LOANS)
        else:
            cols, lam = cfg
            w = fit_logit(X[:, cols], y, lam); p = predict(w, X_test[:, cols])
        out[m]["ll"].append(logloss(p, y_test)); out[m]["perr"].append(abs(p.mean() - true_rate) / true_rate)
        out[m]["auc"].append(0.5 if cfg is None else auc(p, y_test))
    q = np.quantile(rng.beta(d + 0.5, N_LOANS - d + 0.5, 4000), [0.05, 0.95])   # Jeffreys interval
    cover += q[0] <= true_rate <= q[1]; widths.append((q[1] - q[0]) / 2 / (d / N_LOANS) if d else np.nan)

print(f"Loans {N_LOANS:,}, true default rate {true_rate:.2%}, defaults in training data: mean {np.mean(defaults):.0f}, "
      f"10th-90th pct {np.percentile(defaults, 10):.0f}-{np.percentile(defaults, 90):.0f}")
base_ll = np.mean(out["Base rate only"]["ll"])
print(f"{'Model':24}{'log loss':>10}{'vs base':>9}{'AUC':>7}{'PD error':>10}{'worse than base':>17}")
for m, o in out.items():
    ll = np.array(o["ll"])
    print(f"{m:24}{ll.mean():10.4f}{(ll.mean() / base_ll - 1):9.1%}{np.mean(o['auc']):7.3f}{np.mean(o['perr']):10.1%}"
          f"{(ll > np.array(out['Base rate only']['ll'])).mean():17.0%}")
print(f"90% interval for the portfolio default rate: coverage {cover / REPS:.0%}, typical half-width {np.nanmedian(widths):.0%} of the estimate")
for dd in (36, 100, 270, 600):
    print(f"{dd:4d} defaults -> 90% interval about +/-{1.645 / np.sqrt(dd):.0%} of the estimate")

BG, INK, MUTED, BLUE, ORANGE = "#0B1220", "#F4F6FB", "#A9B6CF", "#3987e5", "#d95926"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#33415E",
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 13})
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 10), dpi=135)
fig.suptitle("Forecast from few defaults: simulated case", fontsize=20, fontweight="bold")
names = list(MODELS); vals = [np.mean(out[m]["ll"]) / base_ll * 100 - 100 for m in names]
bars = a.bar(["Base rate\nonly", "2 features", "All 10,\nweak penalty", "All 10,\nstrong penalty"], vals,
             color=[MUTED, BLUE, ORANGE, BLUE], width=0.6)
a.bar_label(bars, fmt="%+.1f%%", padding=4, color=INK)
a.axhline(0, color="#33415E", lw=1)
a.set(title="Out-of-sample log loss vs base rate (lower is better)", ylabel="% vs base rate")
a.set_ylim(-13.5, 3)
dgrid = np.arange(10, 701)
b.plot(dgrid, 1.645 / np.sqrt(dgrid) * 100, color=BLUE, lw=2.5)
for dd, dy in ((36, 5), (100, 5), (270, 5)):
    y = 1.645 / np.sqrt(dd) * 100
    b.plot(dd, y, "o", ms=8, color=ORANGE)
    b.annotate(f"{dd} defaults: ±{y:.0f}%", (dd, y), xytext=(10, 8), textcoords="offset points", color=INK)
b.set(title="Precision of the portfolio default rate", xlabel="Number of defaults observed",
      ylabel="90% interval, ± % of estimate")
fig.tight_layout()
fig.savefig("forecast_few_defaults.png")
