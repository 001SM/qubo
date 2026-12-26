"""验证：SA-v1/v4用QUBO(0/1)，Pure-SA用Ising(-1/+1)，这是两个不同的问题"""
import sys
sys.path.insert(0, r'D:\玻色\合并退火')
import numpy as np

N = 50
np.random.seed(42)
h = np.random.randn(N) * 0.5
J = np.zeros((N, N))
for i in range(N):
    for j in range(i+1, N):
        if np.random.random() < 0.2:
            J[i, j] = np.random.randn()
J = J + J.T

# Ising能量 (-1/+1)
def ising_E(J, h, s):
    return float(s @ J @ s + h @ s)

# QUBO能量 (0/1)
def qubo_E(J, h, x):
    return float(x @ J @ x + h @ x)

# SA-v4找到的QUBO最优解
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single
nb = _make_neighbor_list(J)
qubo_bits, qubo_e = _run_sa_single(h, nb, 5.0, 0.001, 8000, seed=42, init_mode=0, cooling_type=0)

# 把QUBO(0/1)转成Ising(-1/+1): s = 2x - 1
ising_from_qubo = 2 * qubo_bits - 1
e_ising_from_qubo = ising_E(J, h, ising_from_qubo)

print("=== 问题对比 ===")
print("QUBO最优解 (0/1): x[:10] =", qubo_bits[:10])
print("QUBO能量:           E_qubo = %.4f" % qubo_e)
print("转成Ising(-1/+1):  s[:10] =", ising_from_qubo[:10])
print("Ising能量:          E_ising = %.4f" % e_ising_from_qubo)
print()

# Pure-SA找到的Ising最优解
s = np.random.choice([-1,1], size=N).astype(np.int8)
e = ising_E(J, h, s)
best_s, best_e = s.copy(), e
lf = h + J.dot(s.astype(float))
for step in range(250000):
    T = 2.0 * (0.001/2.0)**(step/250000)
    i = np.random.randint(N)
    old = s[i]
    de = -2*old*lf[i]
    if de < 0 or np.random.random() < np.exp(-de/T):
        s[i] = -old
        e += de
        lf += 2.0*s[i]*J[i,:]
        if e < best_e:
            best_e = e
            best_s = s.copy()

# 把Ising(-1/+1)转成QUBO(0/1): x = (s+1)/2
qubo_from_ising = ((best_s + 1) // 2).astype(int)
e_qubo_from_ising = qubo_E(J, h, qubo_from_ising)

print("Ising最优解(-1/+1): s[:10] =", best_s[:10])
print("Ising能量:           E_ising = %.4f" % best_e)
print("转成QUBO(0/1):      x[:10] =", qubo_from_ising[:10])
print("QUBO能量:            E_qubo = %.4f" % e_qubo_from_ising)
print()

print("=== 根本问题 ===")
print("SA-v4 QUBO能量:    %.4f (这是QUBO最优)" % qubo_e)
print("Pure-SA Ising能量: %.4f (这是Ising最优)" % best_e)
print("QUBO最优转Ising:   %.4f vs Ising最优: %.4f (差 %.1f%%)" 
      % (e_ising_from_qubo, best_e, (e_ising_from_qubo-best_e)/abs(best_e)*100))
