import numpy as np
import matplotlib.pyplot as plt
import time
import os
import hashlib
import json
from collections import namedtuple

import seaborn as sns
sns.set_style("whitegrid")
sns.set_palette("deep")

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False,
    "axes.edgecolor": "#626262",
    "axes.linewidth": 0.9,
    "grid.color": "#D8D8D8",
    "grid.linewidth": 0.7,
    "savefig.bbox": None
})

model = "pr_imp"
os.makedirs(model, exist_ok = True)

# Fixed seeds and experiment parameters
seed = 100
seed_dpp = 314159
seed_test = seed+100000
signature_level = 2
signature_dim = 6
T = 1.0
N = 200
M = 5000
M_test = 5000
M_dpp = 15000
I_FB = 100
checkpoint_every = 10
dt = T/N
tt = np.linspace(0.0, T, N+1)

q0 = 1.0
eta = 0.15
kappa = 1.0
rho = 2.0
lam = 0.2
chi = 3.0
rho_c = 1.0e-5
decay = np.exp(-rho*dt)

ridge_dpp = 1.0e-6
ridge_fb = 1.0e-3
fb_std_floor = 1.0e-4
fb_z_clip = 8.0
relax_sto = 0.8
relax_det = 0.8
relax_sta = 0.8
sto_backtrack_factor = 0.5
sto_max_backtracks = 14
sto_accept_atol = 1.0e-12
sto_accept_rtol = 1.0e-10

# The six-letter signature and the regression features are fixed at level two.
assert signature_level == 2 and signature_dim == 6
assert len({seed, seed_test, seed_dpp}) == 3
assert 0.0 < min(relax_sto, relax_det, relax_sta) <= max(relax_sto, relax_det, relax_sta) <= 1.0
F = 1+signature_dim+signature_dim**2
signature_letters = ["t", "Spr", "Dep", "Imb", "I", "Vol"]
feature_names = ["$1$"]
feature_names += ["$S^{" + a + "}$" for a in signature_letters]
feature_names += ["$S^{" + a + "," + b + "}$" for a in signature_letters for b in signature_letters]

# First level and the three words (t,I), (I,t) and (Imb,I)
level2_start = 1+signature_dim
selected_signature_ind = list(range(level2_start))
selected_signature_ind += [level2_start+4, level2_start+4*signature_dim, level2_start+3*signature_dim+4]
regression_signature_ind = selected_signature_ind[1:]

K2 = T+kappa**2*(1.0-np.exp(-2.0*rho*T))/(2.0*rho)
Lf = max(2.0*eta, lam*0.75**2, 2.0*rho/kappa)
Lg = max(2.0*eta, chi, 1.0/kappa)
volterra_factor = 1.0+(T+1.0)*K2

Sample = namedtuple("Sample", "Phi phi2 market drift sigma")
State = namedtuple("State", "Q R")
Regression = namedtuple("Regression", "mean std beta")
Bellman = namedtuple("Bellman", "P p gain offset")
Policy = namedtuple("Policy", "u u_T state coeff2 coeff2_T")

# Piecewise-linear signature of (t/T, spread, depth, imbalance, 2I, volatility driver)
def time_extended_signature(market):
    m = len(market)
    Phi = np.zeros([m, N+1, F], dtype = np.float32)
    Phi[:, :, 0] = 1.0
    level1 = np.zeros([m, signature_dim])
    level2 = np.zeros([m, signature_dim, signature_dim])
    dx = np.empty([m, signature_dim])
    for k in range(N):
        dx[:, 0] = (tt[k+1]-tt[k])/T
        dx[:, 1:] = market[:, k+1]-market[:, k]
        dx[:, 4] *= 2.0
        level2 += np.einsum("mi,mj->mij", level1, dx)
        level2 += 0.5*np.einsum("mi,mj->mij", dx, dx)
        level1 += dx
        Phi[:, k+1, 1:level2_start] = level1
        Phi[:, k+1, level2_start:] = level2.reshape(m, -1)
    return Phi

def jacobi_step(x, theta, vol, dW):
    x_clip = np.clip(x, 1.0e-8, 1.0-1.0e-8)
    drift = 0.5*(theta-x_clip)*dt
    diffu = vol*np.sqrt(x_clip*(1.0-x_clip))*dW
    return np.clip(x+drift+diffu, 0.0, 1.0)

def simulate_market(m, local_seed):
    rng = np.random.default_rng(local_seed)
    dW = rng.normal(size = [m, N, 5])*np.sqrt(dt)
    market = np.zeros([m, N+1, 5])
    market[:, 0] = [0.3, 0.7, 0.0, 0.0, 0.4]
    for k in range(N):
        x = market[:, k]
        market[:, k+1, 0] = jacobi_step(x[:, 0], 0.3, 0.55, dW[:, k, 0])
        market[:, k+1, 1] = jacobi_step(x[:, 1], 0.7, 0.45, dW[:, k, 1])
        market[:, k+1, 2] = np.clip(x[:, 2]-0.4*x[:, 2]*dt+0.65*dW[:, k, 2], -1.0, 1.0)
        market[:, k+1, 3] = np.clip(x[:, 3]-0.3*x[:, 3]*dt+0.30*dW[:, k, 3], -0.5, 0.5)
        market[:, k+1, 4] = jacobi_step(x[:, 4], 0.4, 0.50, dW[:, k, 4])
    del dW
    sigma = 0.25+0.5*market[:, :, 4]
    drift = market[:, :, 3].copy()
    Phi = time_extended_signature(market)
    # Accumulate signature norms in double precision for both ADP and FB.
    phi2 = np.einsum("mnf,mnf->mn", Phi, Phi, dtype = np.float64)
    return Sample(Phi, phi2, market, drift, sigma)

# Quadratic ridge regression with an unpenalized intercept
def quadratic_basis(x, mean, std, z_clip = None):
    z = np.ascontiguousarray(((x-mean)/std).T)
    if z_clip is not None:
        np.clip(z, -z_clip, z_clip, out = z)
    p = x.shape[1]
    B = np.empty([1+p+p*(p+1)//2, len(x)])
    B[0] = 1.0
    B[1:p+1] = z
    start = p+1
    for j in range(p):
        stop = start+p-j
        np.multiply(z[j], z[j:], out = B[start:stop])
        start = stop
    return B.T

def fit_quadratic(x, y, ridge_value, std_floor = 1.0e-8, z_clip = None):
    mean = np.mean(x, axis = 0)
    std = np.maximum(np.std(x, axis = 0), std_floor)
    B = quadratic_basis(x, mean, std, z_clip)
    A = B.T@B/len(x)
    diagonal = np.arange(1, len(A))
    A[diagonal, diagonal] += ridge_value
    b = B.T@y/len(x)
    beta = np.linalg.solve(A, b)
    return Regression(mean, std, beta), B@beta

def predict_quadratic(x, fit, z_clip = None):
    return quadratic_basis(x, fit.mean, fit.std, z_clip)@fit.beta

# Left-endpoint quadrature for the inventory and the Volterra convolution
def state(u):
    Q = np.empty([len(u), N+1], order = "F")
    R = np.empty_like(Q)
    Q[:, 0] = q0
    R[:, 0] = 0.0
    for k in range(N):
        Q[:, k+1] = Q[:, k]-dt*u[:, k]
        R[:, k+1] = decay*R[:, k]+kappa*dt*decay*u[:, k]
    return State(Q, R)

# h is the derivative through future states, divided by dt.
def adjoint_h(drift, sigma, Q, R):
    adj_Q = chi*Q[:, -1]
    adj_R = R[:, -1]/kappa
    h = np.empty([len(Q), N], order = "F")
    for k in range(N-1, -1, -1):
        h[:, k] = -adj_Q+kappa*decay*adj_R
        adj_Q += dt*(lam*sigma[:, k]**2*Q[:, k]-drift[:, k])
        adj_R = decay*adj_R+dt*2.0*rho/kappa*R[:, k]
    return h

# Stochastic alpha = g Phi^T. The terminal rate is optimized separately at zero.
def stochastic_policy(g, data):
    u = g*data.phi2[:, :-1]
    coeff2 = g**2*data.phi2[:, :-1]
    return Policy(u, 0.0, state(u), coeff2, 0.0)

def deterministic_policy(alpha, data):
    u = np.einsum("mnf,nf->mn", data.Phi[:, :-1], alpha)
    coeff2 = np.sum(alpha**2, axis = 1)[None, :]
    return Policy(u, 0.0, state(u), coeff2, 0.0)

# The static coefficient is shared by all times, including the terminal atom.
def static_policy(alpha, data):
    u = np.einsum("mnf,f->mn", data.Phi[:, :-1], alpha)
    u_T = data.Phi[:, -1]@alpha
    coeff2_T = np.sum(alpha**2)
    coeff2 = np.full([1, N], coeff2_T)
    return Policy(u, u_T, state(u), coeff2, coeff2_T)

def objective(policy, data):
    u = policy.u
    Q = policy.state.Q
    R = policy.state.R
    temporary = dt*eta*np.sum(u**2, axis = 1)+eta*policy.u_T**2
    transient = dt*rho/kappa*np.sum(R[:, :-1]**2, axis = 1)+R[:, -1]**2/(2.0*kappa)
    inventory = dt*lam/2.0*np.sum((data.sigma[:, :-1]*Q[:, :-1])**2, axis = 1)+chi/2.0*Q[:, -1]**2
    signal = -dt*np.sum(data.drift[:, :-1]*Q[:, :-1], axis = 1)
    penalty = rho_c*(dt*np.sum(policy.coeff2, axis = 1)+policy.coeff2_T)
    paths = temporary+transient+inventory+signal+penalty
    if not np.all(np.isfinite(paths)):
        raise FloatingPointError("Non-finite objective on at least one path.")
    return {"J": np.mean(paths), "paths": paths, "temporary": np.mean(temporary), "transient": np.mean(transient), "inventory": np.mean(inventory), "signal": np.mean(signal), "penalty": np.mean(penalty)}

def paired_stats(cost, reference):
    diff = cost["paths"]-reference["paths"]
    return np.mean(diff), np.std(diff, ddof = 1)/np.sqrt(len(diff))

# ADP continuation values are quadratic in (Q,R). Project the fitted Hessian onto the PSD cone.
def dpp_step(predicted, phi2_k, drift_k, sigma_k):
    P_bar = np.empty([len(predicted), 2, 2])
    P_bar[:, 0, 0] = predicted[:, 0]
    P_bar[:, 0, 1] = predicted[:, 1]
    P_bar[:, 1, 0] = predicted[:, 1]
    P_bar[:, 1, 1] = predicted[:, 2]
    eigen = np.linalg.eigh(P_bar)
    eigval = np.maximum(eigen[0], 0.0)
    eigvec = eigen[1]
    P_bar = np.einsum("mik,mk,mjk->mij", eigvec, eigval, eigvec)
    p_bar = predicted[:, 3:5]

    # Minimize over u using the least coefficient penalty rho_c*u^2/||Phi||^2.
    A = np.array([1.0, decay])
    B = np.array([-dt, kappa*dt*decay])
    PB = np.einsum("mij,j->mi", P_bar, B)
    APB = PB*A
    Bp = np.einsum("j,mj->m", B, p_bar)
    den = 2.0*dt*(eta+rho_c/phi2_k)+np.einsum("j,mj->m", B, PB)
    gain = -APB/den[:, None]
    offset = -Bp/den

    P = P_bar*A[None, :, None]*A[None, None, :]
    P[:, 0, 0] += dt*lam*sigma_k**2
    P[:, 1, 1] += 2.0*dt*rho/kappa
    P -= APB[:, :, None]*APB[:, None, :]/den[:, None, None]
    p = p_bar*A
    p[:, 0] -= dt*drift_k
    p -= APB*Bp[:, None]/den[:, None]
    return Bellman(P, p, gain, offset)

# Only the five current market variables enter the continuation regression.
def fit_dpp():
    data = simulate_market(M_dpp, seed_dpp)
    P = np.zeros([M_dpp, 2, 2])
    p = np.zeros([M_dpp, 2])
    P[:, 0, 0] = chi
    P[:, 1, 1] = 1.0/kappa
    fits = [None]*N
    for k in range(N-1, -1, -1):
        target = np.column_stack((P[:, 0, 0], P[:, 0, 1], P[:, 1, 1], p))
        result = fit_quadratic(data.market[:, k], target, ridge_dpp)
        fits[k] = result[0]
        step = dpp_step(result[1], data.phi2[:, k], data.drift[:, k], data.sigma[:, k])
        P = step.P
        p = step.p
    return fits

def get_dpp():
    # Increment the cache version if the market dynamics, signature or regression change.
    params = [7, seed_dpp, M_dpp, N, T, eta, kappa, rho, lam, chi, rho_c, ridge_dpp, signature_level, signature_dim]
    hash_id = hashlib.sha256(json.dumps(params).encode()).hexdigest()[:12]
    filename = os.path.join(model, "dpp_reference_signature_" + hash_id + ".npz")
    if os.path.exists(filename):
        with np.load(filename) as cache:
            mean = cache["dpp_mean"]
            std = cache["dpp_std"]
            beta = cache["dpp_beta"]
        print("Loaded cached ADP reference:", filename)
        return [Regression(mean[k], std[k], beta[k]) for k in range(N)]
    fits = fit_dpp()
    np.savez_compressed(filename, dpp_mean = [fit.mean for fit in fits], dpp_std = [fit.std for fit in fits], dpp_beta = [fit.beta for fit in fits])
    print("Saved ADP reference:", filename)
    return fits

def evaluate_dpp(fits, data):
    m = len(data.market)
    u = np.empty([m, N])
    Q = np.empty([m, N+1], order = "F")
    R = np.empty_like(Q)
    Q[:, 0] = q0
    R[:, 0] = 0.0
    for k in range(N):
        predicted = predict_quadratic(data.market[:, k], fits[k])
        step = dpp_step(predicted, data.phi2[:, k], data.drift[:, k], data.sigma[:, k])
        u[:, k] = step.gain[:, 0]*Q[:, k]+step.gain[:, 1]*R[:, k]+step.offset
        Q[:, k+1] = Q[:, k]-dt*u[:, k]
        R[:, k+1] = decay*R[:, k]+kappa*dt*decay*u[:, k]
    coeff2 = u**2/data.phi2[:, :-1]
    policy = Policy(u, 0.0, State(Q, R), coeff2, 0.0)
    return objective(policy, data)

# FB gradients for deterministic and static coefficients in the inherited Hilbert norm
def rate_gradient(policy, data):
    h = adjoint_h(data.drift, data.sigma, policy.state.Q, policy.state.R)
    return 2.0*eta*policy.u+h

def deterministic_gradient(policy, data):
    grad = rate_gradient(policy, data)
    return np.einsum("mn,mnf->nf", grad, data.Phi[:, :-1])/len(grad)

def static_gradient(policy, data):
    grad = rate_gradient(policy, data)
    running = dt*np.einsum("mn,mnf->f", grad, data.Phi[:, :-1])/len(grad)
    terminal = 2.0*eta*np.einsum("m,mf->f", policy.u_T, data.Phi[:, -1])/len(grad)
    return (running+terminal)/(T+1.0)

def fb_step(alpha, grad, gamma, relax):
    prox = (alpha-gamma*grad)/(1.0+2.0*gamma*rho_c)
    return (1.0-relax)*alpha+relax*prox

def predictors(features, policy, k):
    return np.column_stack((features[k], policy.state.Q[:, k], policy.state.R[:, k]))

def stochastic_update(g, policy, data, features, gamma):
    h = adjoint_h(data.drift, data.sigma, policy.state.Q, policy.state.R)
    h_cond = np.empty_like(h)
    fits = []
    for k in range(N):
        x = predictors(features, policy, k)
        result = fit_quadratic(x, h[:, k], ridge_fb, fb_std_floor, fb_z_clip)
        fits.append(result[0])
        h_cond[:, k] = result[1]

    # Choose the step using only the training sample.
    grad = 2.0*eta*policy.u+h_cond
    current_J = objective(policy, data)["J"]
    threshold = current_J+sto_accept_atol+sto_accept_rtol*abs(current_J)
    for backtracks in range(sto_max_backtracks+1):
        trial = fb_step(g, grad, gamma, relax_sto)
        try:
            candidate_J = objective(stochastic_policy(trial, data), data)["J"]
        except FloatingPointError:
            candidate_J = np.inf
        if candidate_J <= threshold:
            return trial, fits, gamma, backtracks
        if backtracks < sto_max_backtracks:
            gamma *= sto_backtrack_factor
    return g, fits, 0.0, sto_max_backtracks

def stochastic_test_update(g, policy, features, fits, gamma):
    if gamma == 0.0:
        return g
    h_cond = np.empty_like(policy.u)
    for k in range(N):
        x = predictors(features, policy, k)
        h_cond[:, k] = predict_quadratic(x, fits[k], fb_z_clip)
    return fb_step(g, 2.0*eta*policy.u+h_cond, gamma, relax_sto)

# Fit ADP on its own independent paths before allocating the two FB samples.
begin_total = time.perf_counter()
print("Seed =", seed, "F =", F, "M =", M, "N =", N)
dpp_fits = get_dpp()
train = simulate_market(M, seed)
test = simulate_market(M_test, seed_test)
dpp_train = evaluate_dpp(dpp_fits, train)
dpp_test = evaluate_dpp(dpp_fits, test)
print("ADP objective (train, test):", dpp_train["J"], dpp_test["J"])

# A sample maximum gives only an empirical proxy for the stochastic bound.
C2_sto = np.max(train.phi2)
C2_det = np.max(np.mean(train.phi2, axis = 0))
C2_sta = np.mean(dt*np.sum(train.phi2[:, :-1], axis = 1)+train.phi2[:, -1])/(T+1.0)
L_sto = C2_sto*volterra_factor*max(Lf, Lg)
L_det = C2_det*volterra_factor*max(Lf, Lg)
L_sta = C2_sta*volterra_factor*max(Lf, Lg)
gam_sto_base = 0.95/L_sto
gam_det = 0.95/L_det
gam_sta = 0.95/L_sta
print("Training C^2 (sto, det, sta):", C2_sto, C2_det, C2_sta)
print("Initial step sizes (sto, det, sta):", gam_sto_base, gam_det, gam_sta)

# Store only the selected regression coordinates in time-major order.
features_train = np.ascontiguousarray(train.Phi[:, :-1, regression_signature_ind].transpose(1, 0, 2))
features_test = np.ascontiguousarray(test.Phi[:, :-1, regression_signature_ind].transpose(1, 0, 2))
g_sto = np.zeros([M, N])
g_sto_test = np.zeros([M_test, N])
alpha_det = np.zeros([N, F])
alpha_sta = np.zeros(F)
t_sto = 0.0
t_det = 0.0
t_sta = 0.0
steps = np.zeros([I_FB, 3])
classes = ["sto", "det", "sta"]
history = {"i": [], "t_sto": [], "t_det": [], "t_sta": [], "gamma_sto": [], "backtracks_sto": [], "max_abs_g_sto": [], "max_abs_u_sto": []}
for name in classes:
    for key in ["J_{}_train", "J_{}_test", "gap_{}_train", "gap_{}_test", "se_{}_test"]:
        history[key.format(name)] = []

# Checkpoints contain evaluation only. The timers cover training from synthesis to the relaxed update.
for i in range(I_FB+1):
    if i%checkpoint_every == 0 or i == I_FB:
        sto_train = stochastic_policy(g_sto, train)
        det_train = deterministic_policy(alpha_det, train)
        sta_train = static_policy(alpha_sta, train)
        sto_test = stochastic_policy(g_sto_test, test)
        det_test = deterministic_policy(alpha_det, test)
        sta_test = static_policy(alpha_sta, test)
        costs_train = [objective(policy, train) for policy in (sto_train, det_train, sta_train)]
        costs_test = [objective(policy, test) for policy in (sto_test, det_test, sta_test)]
        history["i"].append(i)
        for j, name in enumerate(classes):
            paired = paired_stats(costs_test[j], dpp_test)
            history["J_"+name+"_train"].append(costs_train[j]["J"])
            history["J_"+name+"_test"].append(costs_test[j]["J"])
            history["gap_"+name+"_train"].append(costs_train[j]["J"]-dpp_train["J"])
            history["gap_"+name+"_test"].append(paired[0])
            history["se_"+name+"_test"].append(paired[1])
        history["t_sto"].append(t_sto)
        history["t_det"].append(t_det)
        history["t_sta"].append(t_sta)
        # Iteration zero is the initial policy, before any steps or backtracks.
        history["gamma_sto"].append(steps[i-1, 1] if i else 0.0)
        history["backtracks_sto"].append(steps[i-1, 2] if i else 0)
        history["max_abs_g_sto"].append(np.max(np.abs(g_sto)))
        history["max_abs_u_sto"].append(np.max(np.abs(sto_train.u)))
        print("FB iteration", i, "test objectives (sto, det, sta):", [round(float(cost["J"]), 9) for cost in costs_test])
    if i == I_FB:
        break

    begin_sto = time.perf_counter()
    sto_train = stochastic_policy(g_sto, train)
    update = stochastic_update(g_sto, sto_train, train, features_train, gam_sto_base)
    g_sto = update[0]
    fits = update[1]
    gamma = update[2]
    backtracks = update[3]
    t_sto += time.perf_counter()-begin_sto
    steps[i] = [i+1, gamma, backtracks]
    if gamma == 0.0:
        print("Stochastic step rejected at iteration", i+1)

    # Apply the frozen regressions and the accepted step to independent test paths.
    sto_test = stochastic_policy(g_sto_test, test)
    g_sto_test = stochastic_test_update(g_sto_test, sto_test, features_test, fits, gamma)

    begin_det = time.perf_counter()
    det_train = deterministic_policy(alpha_det, train)
    grad_det = deterministic_gradient(det_train, train)
    alpha_det = fb_step(alpha_det, grad_det, gam_det, relax_det)
    t_det += time.perf_counter()-begin_det

    begin_sta = time.perf_counter()
    sta_train = static_policy(alpha_sta, train)
    grad_sta = static_gradient(sta_train, train)
    alpha_sta = fb_step(alpha_sta, grad_sta, gam_sta, relax_sta)
    t_sta += time.perf_counter()-begin_sta

# Signed paired differences are relative to an approximate reference.
costs = [dpp_test]+costs_test
summary_names = ["ADP", "sto", "det", "sta"]
header = ["seed"]+[key+"_"+name+"_test" for key in ("J", "state", "penalty") for name in summary_names]
summary = [seed]+[cost["J"] for cost in costs]
summary += [cost["J"]-cost["penalty"] for cost in costs]
summary += [cost["penalty"] for cost in costs]
np.savetxt(os.path.join(model, "summary.csv"), [summary], fmt = "%.12g", delimiter = ",", header = ",".join(header), comments = "")

header = "iteration,sto_minus_ADP_test,SE_sto_test,det_minus_ADP_test,SE_det_test,sta_minus_ADP_test,SE_sta_test,sto_minus_ADP_train,det_minus_ADP_train,sta_minus_ADP_train,sto_update_time_s,det_update_time_s,sta_update_time_s,gamma_sto,backtracks_sto,max_abs_g_sto,max_abs_u_sto"
keys = ["i", "gap_sto_test", "se_sto_test", "gap_det_test", "se_det_test", "gap_sta_test", "se_sta_test"]
keys += ["gap_sto_train", "gap_det_train", "gap_sta_train", "t_sto", "t_det", "t_sta", "gamma_sto", "backtracks_sto", "max_abs_g_sto", "max_abs_u_sto"]
comparison = np.column_stack([history[key] for key in keys])
np.savetxt(os.path.join(model, "comparison_" + str(seed) + ".csv"), comparison, fmt = "%.12g", delimiter = ",", header = header, comments = "")
np.savetxt(os.path.join(model, "steps_" + str(seed) + ".csv"), steps, fmt = ["%d", "%.12g", "%d"], delimiter = ",", header = "iteration,gamma_sto,backtracks_sto", comments = "")
np.savez_compressed(os.path.join(model, "history_" + str(seed) + ".npz"), **history)

print("Test objectives (ADP, sto, det, sta):", np.asarray(summary[1:5]))
print("Backtracked steps:", np.count_nonzero(steps[:, 2]))
print("Rejected steps:", np.count_nonzero(steps[:, 1] == 0.0))
for name in classes:
    print(name + " - ADP:", history["gap_"+name+"_test"][-1], "+/-", history["se_"+name+"_test"][-1])
print("Total elapsed time before plotting:", round(time.perf_counter()-begin_total, 2), "seconds")

# Figures with fixed plotting frames, including both axes of the timing plot
# Specify the frame in physical units. Both axes measure 4 cm when the PNG is included at height 5 cm.
figsize = (5.0, 4.2)
dpi = 300
frame_side = 0.80*figsize[1]
frame_width = frame_side/figsize[0]
frame_height = frame_side/figsize[1]
axes_rect = [(1.0-frame_width)/2.0, 0.15, frame_width, frame_height]
colors = ["#0072B2", "#D55E00", "#009E73"]
markers = ["o", "s", "^"]
styles = ["--", "-.", ":"]
feature_colors = sns.color_palette("tab10", n_colors = len(selected_signature_ind))
state_colors = ["#0072B2", "#D55E00", "#009E73"]
state_names = ["$U^{n,\\alpha}$", "$Q^{n,\\alpha}$", "$R^{n,\\alpha}$"]
II_FB = np.asarray(history["i"])

def create_axes():
    fig = plt.figure(figsize = figsize, dpi = 100)
    return fig.add_axes(axes_rect)

def save_figure(ax, name):
    fig = ax.figure
    filename = os.path.join(model, name + "_" + str(seed) + ".png")
    # Fix label positions and keep the entire canvas, even for a second y-axis.
    ax.xaxis.set_label_coords(0.5, -0.105)
    ax.yaxis.set_label_coords(-0.176, 0.5)
    for other in fig.axes[1:]:
        other.set_position(axes_rect)
        other.yaxis.set_label_coords(1.166, 0.5)
        for spine in other.spines.values():
            spine.set_visible(False)
    for panel in fig.axes:
        size = panel.get_position().size*fig.get_size_inches()
        np.testing.assert_allclose(size, [frame_side, frame_side], rtol = 0.0, atol = 1.0e-10)
    fig.savefig(filename, dpi = dpi, bbox_inches = fig.bbox_inches.frozen(), pad_inches = 0.0)
    # Display the exported canvas in notebooks to prevent automatic cropping.
    if "inline" in plt.get_backend().lower():
        from IPython.display import Image, display
        display(Image(filename = filename, width = 500))
    plt.close(fig)

def add_headroom(ax, fraction):
    ymin = ax.get_ylim()[0]
    ymax = ax.get_ylim()[1]
    ax.set_ylim([ymin, ymax+fraction*(ymax-ymin)])

# A linear region around zero preserves signed differences on either side of ADP.
def difference_axis(ax):
    ax.set_yscale("symlog", linthresh = 0.01)
    ax.axhline(0.0, color = "gray", linewidth = 0.8, linestyle = ":")
    ax.set_xlim([0, I_FB])
    ax.set_xlabel("Number of FB iterations $i$")

# Out-of-sample objective
ax = create_axes()
for j, name in enumerate(classes):
    ax.plot(II_FB, history["J_"+name+"_test"], color = colors[j], linestyle = styles[j], label = name)

ax.axhline(dpp_test["J"], color = "black", linewidth = 1.0, label = "ADP")
ax.set_xlim([0, I_FB])
ax.set_xlabel("Number of FB iterations $i$")
ax.set_ylabel("Test objective $\\mathcal{J}_n$")
ax.legend(ncol = 2, loc = "upper right")
save_figure(ax, "objective")

# Signed paired differences and cumulative training times at the same checkpoints
ax1 = create_axes()
ax2 = ax1.twinx()
ax2.grid(False)
for j, name in enumerate(classes):
    ax1.plot(II_FB, history["gap_"+name+"_test"], color = colors[j], marker = markers[j], markersize = 3.5, clip_on = False, zorder = 3, label = name + " − ADP")
    ax2.plot(II_FB, history["t_"+name], color = colors[j], linestyle = styles[j], linewidth = 1.4, label = name + " time")

difference_axis(ax1)
ax1.set_ylabel("Signed test objective difference")
ax2.set_ylabel("Cumulative FB update time [s]")
ax2.set_ylim([0.0, 1.42*max(t_sto, t_det, t_sta)])
handles = ax1.get_lines()[:3]+ax2.get_lines()
ax1.legend(handles = handles, loc = "upper right", ncol = 2, columnspacing = 1.0, handletextpad = 0.5)
save_figure(ax1, "convergence")

# Signed differences on the training sample
ax = create_axes()
for j, name in enumerate(classes):
    ax.plot(II_FB, history["gap_"+name+"_train"], color = colors[j], marker = markers[j], markersize = 3.5, clip_on = False, zorder = 3, label = name + " − ADP")

difference_axis(ax)
ax.set_ylabel("Signed training objective difference")
ax.legend(loc = "upper right")
save_figure(ax, "training_gap")

# Selected time-extended signature features along one testing path
ax = create_axes()
for j, ind in enumerate(selected_signature_ind):
    ax.plot(tt, test.Phi[0, :, ind], color = feature_colors[j], label = feature_names[ind])

ax.set_xlim([0.0, T])
add_headroom(ax, 0.32)
ax.set_xlabel("Time $t$")
ax.set_ylabel("Signature coordinates of $\\Phi^n_t$")
ax.legend(ncol = 4, loc = "upper center", columnspacing = 0.9, handletextpad = 0.4, handlelength = 1.6)
save_figure(ax, "feat_proc")

# Rates and states on their respective time grids (no separate terminal marker)
ax = create_axes()
for j, policy in enumerate((sto_test, det_test, sta_test)):
    if j < 2:
        ax.plot(tt[:-1], policy.u[0], color = state_colors[0], linestyle = styles[j])
    else:
        u_sta_plot = np.append(policy.u[0], policy.u_T[0])
        ax.plot(tt, u_sta_plot, color = state_colors[0], linestyle = styles[j])
    ax.plot(tt, policy.state.Q[0], color = state_colors[1], linestyle = styles[j])
    ax.plot(tt, policy.state.R[0], color = state_colors[2], linestyle = styles[j])

for j in range(3):
    ax.plot([], [], color = state_colors[j], label = state_names[j])
    ax.plot([], [], color = "black", linestyle = styles[j], label = classes[j])

ax.set_xlim([0.0, T])
add_headroom(ax, 0.16)
ax.set_xlabel("Time $t$")
ax.set_ylabel("Trading rate, inventory and impact")
ax.legend(ncol = 3, loc = "upper center", columnspacing = 1.4, handletextpad = 0.5)
save_figure(ax, "stat_proc")

# The coefficient norms of sto and det are shown on [0,T), and sta includes T.
norm_sto = np.abs(g_sto_test[0])*np.sqrt(test.phi2[0, :-1])
norm_det = np.linalg.norm(alpha_det, axis = 1)
norm_sta = np.full(N+1, np.linalg.norm(alpha_sta))
ax = create_axes()
ax.plot(tt[:-1], norm_sto, color = colors[0], linestyle = styles[0], label = "sto")
ax.plot(tt[:-1], norm_det, color = colors[1], linestyle = styles[1], label = "det")
ax.plot(tt, norm_sta, color = colors[2], linestyle = styles[2], label = "sta")
ax.set_xlim([0.0, T])
ax.set_xlabel("Time $t$")
ax.set_ylabel("Coefficient norm $\\Vert\\alpha_t\\Vert$")
ax.legend(loc = "upper center", ncol = 3)
save_figure(ax, "opt_control")

# All stochastic updates, including any backtracked or rejected steps
ax1 = create_axes()
ax2 = ax1.twinx()
ax2.grid(False)
ax1.step(steps[:, 0], steps[:, 1], where = "mid", color = colors[0], label = "Step size")
ax2.step(steps[:, 0], steps[:, 2], where = "mid", color = colors[1], linestyle = "--", label = "Backtracks")
ax1.set_xlim([0, I_FB])
ax1.set_ylim([0.0, 1.35*gam_sto_base])
ax2.set_ylim([-0.25, max(2, np.max(steps[:, 2])+1)])
ax2.yaxis.set_major_locator(plt.MaxNLocator(integer = True))
ax1.set_xlabel("FB iteration $i$")
ax1.set_ylabel("Accepted stochastic step size")
ax2.set_ylabel("Backtracks")
ax1.legend(handles = ax1.get_lines()+ax2.get_lines(), ncol = 2, loc = "upper center")
save_figure(ax1, "gamma_sto")
