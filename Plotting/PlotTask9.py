import numpy as np
import matplotlib.pyplot as plt

# ---------- Inverse kinematics (Problem 2/3) ----------
def ik(x, y, z, kx=0.0):
    th1 = np.arctan2(y, x)
    th234 = np.arctan2(-kx, np.sqrt(1 - kx**2))
    Xp = np.hypot(x, y) - 50*np.cos(th234)
    Yp = 50 - z - 50*np.sin(th234)
    c3 = (Xp**2 + Yp**2 - 17298) / 17298
    th3 = np.arctan2(np.sqrt(1 - c3**2), c3)
    th2 = np.arctan2(Yp, Xp) - np.arctan2(93*np.sin(th3), 93 + 93*np.cos(th3))
    th4 = th234 - th2 - th3
    return np.array([th1, th2, th3, th4])

# ---------- Forward kinematics and Jacobian (Problem 1/4) ----------
def A(th, d, a, al):
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[ct, -st*ca,  st*sa, a*ct],
                     [st,  ct*ca, -ct*sa, a*st],
                     [0,      sa,     ca,    d],
                     [0,       0,      0,    1]])

def frames(q):
    As = [A(q[0], 50, 0, -np.pi/2), A(q[1], 0, 93, 0),
          A(q[2], 0, 93, 0),        A(q[3], 0, 50, 0)]
    T = [np.eye(4)]
    for Ai in As:
        T.append(T[-1] @ Ai)
    return T

def jacobian(q):
    T = frames(q)
    on = T[4][:3, 3]
    J = np.zeros((6, 4))
    for i in range(4):
        z, o = T[i][:3, 2], T[i][:3, 3]
        J[:3, i] = np.cross(z, on - o)
        J[3:, i] = z
    return J

# ---------- Static torques (Problem 9) ----------
F = np.array([0.0, 0.0, -1.0])           # 1 N along -z0
phi = np.linspace(0, 2*np.pi, 361)
tau = np.zeros((len(phi), 4))
for k, p in enumerate(phi):
    q = ik(150, 32*np.cos(p), 120 + 32*np.sin(p))
    Jv = jacobian(q)[:3, :]
    tau[k] = Jv.T @ F                    # N·mm

# sanity check against the table (N·mm)
for p in [0, np.pi/2, np.pi, 3*np.pi/2]:
    q = ik(150, 32*np.cos(p), 120 + 32*np.sin(p))
    print(f"phi={p:5.2f}:", np.round(jacobian(q)[:3].T @ F, 2))

tau_Nm = tau / 1000                      # convert to N·m

# ---------- Plot ----------
fig, ax = plt.subplots(figsize=(6, 3.5))
for i in range(4):
    ax.plot(phi, tau_Nm[:, i], label=fr"$\tau_{i+1}$")
ax.set_xlabel(r"$\varphi$ [rad]")
ax.set_ylabel("Joint torque [N·m]")
ax.set_xlim(0, 2*np.pi)
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
ax.grid(True, alpha=0.3)
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig("joint_torques.png", dpi=300)
plt.show()