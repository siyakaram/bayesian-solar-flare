import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# =======================
# 1. Load data from CSV
# =======================

df = pd.read_csv("flare_data.csv")   # columns: t,ydata
t = df["t"].values
ydata = df["ydata"].values
N = len(t)

# =======================
# 2. Model + log-likelihood
# =======================

def S_model(t, A, tau, omega):
    return A * np.exp(t) * (1.0 - np.tanh(2.0 * (t - tau))) * np.sin(omega * t)

def log_likelihood(A, tau, omega):
    if not (0 < A < 2 and 1 < tau < 10 and 1 < omega < 20):
        return -np.inf
    ymodel = S_model(t, A, tau, omega)
    sigma = 0.2 * np.maximum(np.abs(ydata), 1.0)
    resid = (ydata - ymodel) / sigma
    return -np.sum(resid**2)

# =======================
# 3. Metropolis–Hastings
# =======================

rng = np.random.default_rng(123)

step_A     = 0.005
step_tau   = 0.02
step_omega = 0.05
n_steps    = 50000

A_chain     = np.zeros(n_steps)
tau_chain   = np.zeros(n_steps)
omega_chain = np.zeros(n_steps)
logpost     = np.zeros(n_steps)

A_chain[0]     = 0.5
tau_chain[0]   = 2.0
omega_chain[0] = 5.0
logpost[0]     = log_likelihood(A_chain[0], tau_chain[0], omega_chain[0])

for i in range(1, n_steps):
    A_prop     = A_chain[i-1]     + rng.normal(0, step_A)
    tau_prop   = tau_chain[i-1]   + rng.normal(0, step_tau)
    omega_prop = omega_chain[i-1] + rng.normal(0, step_omega)

    L_prop = log_likelihood(A_prop, tau_prop, omega_prop)
    L_curr = logpost[i-1]

    log_alpha = L_prop - L_curr
    if log_alpha >= 0:
        accept = True
    else:
        accept = (rng.uniform() < np.exp(log_alpha))

    if accept:
        A_chain[i]     = A_prop
        tau_chain[i]   = tau_prop
        omega_chain[i] = omega_prop
        logpost[i]     = L_prop
    else:
        A_chain[i]     = A_chain[i-1]
        tau_chain[i]   = tau_chain[i-1]
        omega_chain[i] = omega_chain[i-1]
        logpost[i]     = L_curr

# =======================
# 4. Burn-in, traces, histograms
# =======================

burn = n_steps // 2

A_post     = A_chain[burn:]
tau_post   = tau_chain[burn:]
omega_post = omega_chain[burn:]

print("Posterior means:")
print("A    =", np.mean(A_post))
print("tau  =", np.mean(tau_post))
print("omega=", np.mean(omega_post))

# Traces
fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
axes[0].plot(A_chain, lw=0.5);  axes[0].set_ylabel("A")
axes[1].plot(tau_chain, lw=0.5);axes[1].set_ylabel("tau")
axes[2].plot(omega_chain, lw=0.5);axes[2].set_ylabel("omega")
axes[3].plot(logpost, lw=0.5); axes[3].set_ylabel("logpost"); axes[3].set_xlabel("step")
plt.tight_layout()
plt.show()

# Histograms
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
axes[0].hist(A_post, bins=40, density=True, color="C0"); axes[0].set_xlabel("A");   axes[0].set_ylabel("density")
axes[1].hist(tau_post, bins=40, density=True, color="C1"); axes[1].set_xlabel("tau")
axes[2].hist(omega_post, bins=40, density=True, color="C2"); axes[2].set_xlabel("omega")
plt.tight_layout()
plt.show()

# =======================
# 5. Posterior predictive (static)
# =======================

n_sim = 200
sim_curves = np.empty((n_sim, N))
sigma = 0.2 * np.maximum(np.abs(ydata), 1.0)

for k in range(n_sim):
    j = rng.integers(0, len(A_post))
    A_k     = A_post[j]
    tau_k   = tau_post[j]
    omega_k = omega_post[j]
    y_model_k = S_model(t, A_k, tau_k, omega_k)
    y_sim_k   = y_model_k + rng.normal(0, sigma)
    sim_curves[k, :] = y_sim_k

y_pred_mean = sim_curves.mean(axis=0)
y_pred_low  = np.percentile(sim_curves, 2.5, axis=0)
y_pred_high = np.percentile(sim_curves, 97.5, axis=0)

plt.figure(figsize=(8,4))
plt.plot(t, ydata, ".", ms=2, label="data")
plt.plot(t, y_pred_mean, "r-", lw=2, label="predictive mean")
plt.fill_between(t, y_pred_low, y_pred_high, color="r", alpha=0.2, label="95% band")
plt.xlabel("t"); plt.ylabel("intensity"); plt.legend(); plt.tight_layout()
plt.show()

# =======================
# 6. MAP curve
# =======================

idx_map = np.argmax(logpost[burn:]) + burn
A_map     = A_chain[idx_map]
tau_map   = tau_chain[idx_map]
omega_map = omega_chain[idx_map]

print("MAP estimates:")
print(f"A     = {A_map:.4f}")
print(f"tau   = {tau_map:.4f}")
print(f"omega = {omega_map:.4f}")

t_dense = np.linspace(t.min(), t.max(), 2000)
y_map   = S_model(t_dense, A_map, tau_map, omega_map)

plt.figure(figsize=(8,4))
plt.plot(t, ydata, ".", ms=2, label="data")
plt.plot(t_dense, y_map, "r-", lw=2, label="MAP model")
plt.xlabel("t"); plt.ylabel("intensity"); plt.legend(); plt.tight_layout()
plt.show()

# =======================
# 7. LIVE animation from posterior + SAVE
# =======================

fig_live, ax_live = plt.subplots(figsize=(8,4))
ax_live.plot(t, ydata, ".", ms=2, label="data")
line_live, = ax_live.plot(t, np.zeros_like(t), "r-", lw=2, label="simulated curve")
ax_live.set_xlabel("t"); ax_live.set_ylabel("intensity")
ax_live.legend(); ax_live.set_title("Live posterior predictive simulation")

def animate(frame):
    j = rng.integers(0, len(A_post))
    A_k     = A_post[j]
    tau_k   = tau_post[j]
    omega_k = omega_post[j]
    y_model_k = S_model(t, A_k, tau_k, omega_k)
    y_sim_k   = y_model_k + rng.normal(0, sigma)
    line_live.set_ydata(y_sim_k)
    return line_live,

ani = FuncAnimation(fig_live, animate, frames=300, interval=100, blit=False)

# yahan se SAVE karega (GIF). Pillow installed hona chahiye: pip install pillow
ani.save("flare_simulation.gif", writer="pillow", fps=15)

plt.tight_layout()
plt.show()
