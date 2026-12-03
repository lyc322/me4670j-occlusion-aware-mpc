import casadi as ca
opti = ca.Opti()
x = opti.variable()
opti.minimize((x - 3)**2)
opti.subject_to(x >= 0)
opti.solver("ipopt")
sol = opti.solve()
print("Optimal x:", sol.value(x))