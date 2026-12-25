import numpy as np
import matplotlib.pyplot as plt
import time
import os

import seaborn as sns
sns.set_style("whitegrid")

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

model_name = "flat_LQR"
os.makedirs(model_name, exist_ok = True)

d = 2
F = 3
T = 1
M = 5000
N = 200
dt = T/N
tt = np.linspace(0.0, T, N+1)

l = 0
np.random.seed(l)

Q = np.array([[1.0, 0.25], [0.25, 0.75]])
x_star = 0.5*np.ones([1, 1, d, 1])
rho = 0.1

kappa = 3.0
theta = 0.6
sigma = 0.5

# Joint feature and exogenous processes with shared Brownian increments
Phi = np.zeros([M, N+1, F, 1])
Y = np.zeros([M, N+1, d, 1])
dW = np.random.normal(size = [M, N, F, 1], scale = np.sqrt(dt))
Phi[:, 0] = 0.5
Y[:, 0] = np.array([[0.2], [-0.1]])
for n in range(N):
    x = Phi[:, n]
    drift = kappa*(theta-x)*dt
    diffu = sigma*np.sqrt(x*(1.0-x))*dW[:, n]
    Phi[:, n+1] = np.clip(x+drift+diffu, 0.0, 1.0)
    Y[:, n+1] = Y[:, n]-2.0*Y[:, n]*dt+0.2*dW[:, n, :d]

# Empirical moments without storing all pathwise outer products
Y_diff = Y-x_star
Sigma = np.einsum("mtia,mtja->tij", Phi, Phi)/M
r = -np.einsum("mtia,mtja->tij", Y_diff, Phi)/M
Qr = np.matmul(Q, r)
C = np.mean(np.sum(Y_diff*np.matmul(Q, Y_diff), axis = (2, 3)), axis = 0)

# Exact sample-average minimizer with column-wise vectorization
A = np.einsum("tij,ab->tiajb", Sigma, Q).reshape(N+1, d*F, d*F)+rho*np.eye(d*F)
b = np.transpose(Qr, [0, 2, 1]).reshape(N+1, d*F, 1)
alpha_star = np.linalg.solve(A, b).reshape(N+1, F, d).transpose(0, 2, 1)
X_star = np.matmul(alpha_star, Phi)

# Left Riemann sum on [0,T) and a separate terminal cost at T
def quadratic(alpha):
    tracking = np.sum(alpha*np.matmul(Q, np.matmul(alpha, Sigma)), axis = (1, 2))
    penalty = rho*np.sum(np.square(alpha), axis = (1, 2))
    return tracking+penalty

def objective(alpha):
    j = C+quadratic(alpha)-2.0*np.sum(alpha*Qr, axis = (1, 2))
    return dt*np.sum(j[:-1])+j[-1]

# The normal equation cancels the linear term in the objective gap
def objective_gap(alpha):
    j = quadratic(alpha-alpha_star)
    return dt*np.sum(j[:-1])+j[-1]

J_star = objective(alpha_star)

# FB splitting sequence for deterministic controls
I = 100
II_FB = np.arange(0, I+1)
lam = 0.8
gam = 0.1
L = 2.0*F*np.linalg.eigvalsh(Q)[-1]
assert 0.0 < gam <= 1.0/L
assert 0.0 < lam <= 1.0
q = 1.0-lam+lam/(1.0+2.0*gam*rho)
alpha = np.zeros([N+1, d, F])
alpha_FB = [alpha.copy()]
J_FB = [objective(alpha)]

# Cumulative wall-clock time for the FB gradient and update only
t_FB = [0.0]
for i in range(I):
    b1 = time.perf_counter()
    grad_g = 2.0*np.matmul(Q, np.matmul(alpha, Sigma)-r)
    alpha = (1.0-lam)*alpha+lam*(alpha-gam*grad_g)/(1.0+2.0*gam*rho)
    elapsed = time.perf_counter()-b1
    t_FB.append(t_FB[-1]+elapsed)
    alpha_FB.append(alpha.copy())
    J_FB.append(objective(alpha))
    print("FB for I = " + str(i+1) + "/" + str(I))

X_FB = np.matmul(alpha, Phi)

# Numerical checks for the optimality condition, objective and quadratic rate
res = np.matmul(Q, np.matmul(alpha_star, Sigma)-r)+rho*alpha_star
err_FB = np.array([objective_gap(a) for a in alpha_FB])
np.testing.assert_allclose(res, 0.0, atol = 1.0e-12)
np.testing.assert_allclose(err_FB, np.asarray(J_FB)-J_star, rtol = 1.0e-10, atol = 1.0e-12)
assert np.all(err_FB[1:] <= q**2*err_FB[:-1]+1.0e-12)
print("Maximum optimality residual:", np.max(np.abs(res)))
print("Sample-average optimal value:", J_star)
print("Final FB objective:", J_FB[-1])
print("Final FB objective gap:", err_FB[-1])
print("Lipschitz bound:", L)
print("Contraction factor:", q)
print("q^I:", q**I)

# Same canvas and plotting frame in all five files, including the twin axis
# Specify the frame in physical units. Both axes measure 4 cm when the PNG is included at height 5 cm.
figsize = (5.0, 4.2)
dpi = 300
frame_side = 0.80*figsize[1]
frame_width = frame_side/figsize[0]
frame_height = frame_side/figsize[1]
axes_rect = [(1.0-frame_width)/2.0, 0.15, frame_width, frame_height]
feature_colors = plt.cm.turbo(np.linspace(0.05, 0.95, F))
control_colors = np.stack((feature_colors, feature_colors*np.array([0.65, 0.65, 0.65, 1.0])), axis = 0)
x_colors = ["#0072B2", "#56B4E9"]
y_colors = ["#009E73", "#77C7B5"]
style_fb = (0, (3, 5, 1, 5, 1, 5))
style_ref = "-"

def create_axes():
    fig = plt.figure(figsize = figsize, dpi = 100)
    return fig.add_axes(axes_rect)

def save_figure(ax, name):
    fig = ax.figure
    filename = os.path.join(model_name, name + "_" + str(l) + ".png")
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
    else:
        plt.show()
    plt.close(fig)

# Fit only the intercept of log(c)+2*i*log(q) to the last ten positive gaps
fit_idx = np.flatnonzero(err_FB > 0.0)[-10:]
log_c = np.mean(np.log(err_FB[fit_idx])-2.0*II_FB[fit_idx]*np.log(q))
ref_FB = np.exp(log_c+2.0*II_FB*np.log(q))
t_FB_arr = 1000.0*np.asarray(t_FB)

# Sample-average objective gap, fitted rate reference and update time
ax1 = create_axes()
ax2 = ax1.twinx()
ax2.grid(False)
ax1.semilogy(II_FB, err_FB, color = "black", label = "FB")
ax1.semilogy(II_FB, ref_FB, color = "black", linestyle = (0, (1, 4)), label = "$c\\,q^{2i}$")
ax1.set_xlabel("Number of FB iterations $i$")
ax1.set_ylabel("Sample-average objective gap")
ax1.set_xlim([0, I])
ax2.plot(II_FB, t_FB_arr, color = "gray", linestyle = "--", label = "Time")
ax2.set_ylabel("Cumulative FB update time [ms]")
ax2.set_ylim([0.0, 1.45*t_FB_arr[-1]])
ax1.legend(handles = ax1.get_lines()+ax2.get_lines(), loc = "upper right")
save_figure(ax1, "err")

# Phi plot
ax = create_axes()
for j in range(F):
    ax.plot(tt, Phi[0, :, j, 0], label = "$\\varphi^{" + str(j+1) + "}$", color = feature_colors[j])

ax.set_xlim([0.0, T])
ax.set_ylim([0.0, 1.1])
ax.legend(loc = "upper center", ncol = 3)
ax.set_xlabel("Time $t$")
ax.set_ylabel("$\\varphi^{n,j}_t$")
save_figure(ax, "phi")

# Y plot
ax = create_axes()
for j in range(d):
    ax.plot(tt, Y[0, :, j, 0], label = "$Y^{" + str(j+1) + "}$", color = y_colors[j])

ax.set_xlim([0.0, T])
ax.legend(loc = "upper right")
ax.set_xlabel("Time $t$")
ax.set_ylabel("$Y^j_t$")
save_figure(ax, "y")

# Alpha plot
ax = create_axes()
for i in range(d):
    for j in range(F):
        ax.plot(tt, alpha_star[:, i, j], color = control_colors[i, j], linestyle = style_ref)
        ax.plot(tt, alpha_FB[-1][:, i, j], color = control_colors[i, j], linestyle = style_fb)

for j in range(F):
    for i in range(d):
        ax.plot([], [], label = "$\\alpha_{" + str(i+1) + "," + str(j+1) + "}$", color = control_colors[i, j])

ax.plot([], [], label = "$\\widehat{\\alpha}^{\\star}$", color = "black", linestyle = style_ref)
ax.plot([], [], label = "$\\alpha^{(I)}$", color = "black", linestyle = style_fb)
ymin = ax.get_ylim()[0]
ymax = ax.get_ylim()[1]
ax.set_ylim([ymin, ymax+0.27*(ymax-ymin)])
ax.set_xlim([0.0, T])
ax.legend(loc = "upper center", ncol = 4, columnspacing = 1.0, handletextpad = 0.5)
ax.set_xlabel("Time $t$")
ax.set_ylabel("$\\alpha^{i,j}_t$")
save_figure(ax, "alp")

# X plot for the same sample path, with X = alpha Phi and no exogenous Y
ax = create_axes()
for j in range(d):
    ax.plot(tt, X_star[0, :, j, 0], color = x_colors[j], linestyle = style_ref, label = "$X^{n," + str(j+1) + "}$")
    ax.plot(tt, X_FB[0, :, j, 0], color = "black", linestyle = style_fb, linewidth = 1.1)

ax.plot([], [], label = "FB", color = "black", linestyle = style_fb, linewidth = 1.1)
ax.set_xlim([0.0, T])
ax.legend(loc = "upper right")
ax.set_xlabel("Time $t$")
ax.set_ylabel("$X^{n,j}_t$")
save_figure(ax, "x")
