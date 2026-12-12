"""State-of-charge estimation: Coulomb counting compared with an extended Kalman filter.

Cell model: open-circuit voltage OCV(SoC) in series with R0 and one RC pair (R1, C1).
The demo simulates a cell under a varying current profile, then estimates SoC from a
current sensor with a small offset and a voltage sensor with noise, starting from a wrong
initial SoC. Coulomb counting carries the initial error and drifts with the offset; the EKF
corrects both by comparing predicted and measured terminal voltage.
"""
import numpy as np

SOC_PTS = np.linspace(0, 1, 11)
OCV_PTS = np.array([3.00, 3.45, 3.55, 3.62, 3.68, 3.75, 3.83, 3.92, 4.00, 4.08, 4.18])  # NMC-like


def ocv(s):
    return np.interp(s, SOC_PTS, OCV_PTS)


def docv(s, h=1e-4):
    return (ocv(min(s + h, 1)) - ocv(max(s - h, 0))) / (min(s + h, 1) - max(s - h, 0))


class Cell:
    def __init__(self, q_ah=5.0, r0=0.015, r1=0.010, c1=3000.0):
        self.q = q_ah * 3600
        self.r0, self.r1, self.c1 = r0, r1, c1

    def step(self, x, i, dt):
        """x = [SoC, v_rc]; i > 0 is discharge."""
        a = np.exp(-dt / (self.r1 * self.c1))
        return np.array([x[0] - i * dt / self.q, a * x[1] + self.r1 * (1 - a) * i])

    def voltage(self, x, i):
        return ocv(x[0]) - x[1] - self.r0 * i


def ekf(cell, i_meas, v_meas, dt, x0, p0=np.diag([0.04, 1e-4]), q=np.diag([1e-9, 1e-7]), r=1e-4):
    x, P = np.array(x0, float), p0.copy()
    a = np.exp(-dt / (cell.r1 * cell.c1))
    F = np.array([[1.0, 0.0], [0.0, a]])
    out = []
    for i, v in zip(i_meas, v_meas):
        x = cell.step(x, i, dt)
        P = F @ P @ F.T + q
        H = np.array([docv(x[0]), -1.0])
        S = H @ P @ H + r
        K = P @ H / S
        x = x + K * (v - cell.voltage(x, i))
        P = (np.eye(2) - np.outer(K, H)) @ P
        out.append(x[0])
    return np.array(out)


if __name__ == "__main__":
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("figures", exist_ok=True)
    rng = np.random.default_rng(3)
    cell, dt = Cell(), 1.0
    n = 3 * 3600
    t = np.arange(n) * dt
    current = 2.5 + 2.0 * np.sin(2 * np.pi * t / 900) + 1.5 * (rng.random(n) > 0.97)
    x = np.array([0.95, 0.0])
    true_soc, volt = [], []
    for i in current:
        x = cell.step(x, i, dt)
        true_soc.append(x[0])
        volt.append(cell.voltage(x, i))
    true_soc = np.array(true_soc)
    i_meas = current + 0.05                        # 50 mA sensor offset
    v_meas = np.array(volt) + 0.005 * rng.standard_normal(n)
    soc0 = 0.80                                    # wrong initial guess (true 0.95)
    cc = soc0 - np.cumsum(i_meas) * dt / cell.q
    est = ekf(cell, i_meas, v_meas, dt, [soc0, 0.0])
    print(f"final error, Coulomb counting: {100 * abs(cc[-1] - true_soc[-1]):.2f} % SoC")
    print(f"final error, EKF             : {100 * abs(est[-1] - true_soc[-1]):.2f} % SoC")
    print(f"RMS error after first 10 min, EKF: {100 * np.sqrt(np.mean((est[600:] - true_soc[600:]) ** 2)):.2f} % SoC")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t / 3600, 100 * true_soc, label="true SoC", lw=2)
    ax.plot(t / 3600, 100 * cc, "--", label="Coulomb counting")
    ax.plot(t / 3600, 100 * est, label="EKF")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("SoC (%)")
    ax.set_title("SoC estimation from a wrong starting value and an offset current sensor")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/soc_estimation.png", dpi=130)
