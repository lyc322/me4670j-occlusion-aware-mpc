import casadi as ca
import numpy as np
from robot import DT, V_MAX, W_MAX

class MPC:
    def __init__(self, N=20, dt=DT):
        self.N = N
        opti = self.opti = ca.Opti()
        X = self.X = opti.variable(3, N+1)
        U = self.U = opti.variable(2, N)
        self.state = opti.parameter(3)
        self.goal = opti.parameter(3)
        self.prev = opti.parameter(2)
        opti.subject_to(X[:,0] == self.state)
        opti.subject_to(opti.bounded(-0.25, U[0,:], V_MAX))
        opti.subject_to(opti.bounded(-W_MAX, U[1,:], W_MAX))
        cost = 0
        for k in range(N):
            x,y,th = X[0,k], X[1,k], X[2,k]
            v,w = U[0,k], U[1,k]
            nxt = ca.vertcat(x+dt*v*ca.cos(th), y+dt*v*ca.sin(th), th+dt*w)
            opti.subject_to(X[:,k+1] == nxt)
            err = X[:2,k]-self.goal[:2]
            da = X[2,k]-self.goal[2]
            du = U[:,k]-(self.prev if k==0 else U[:,k-1])
            cost += 3*ca.sumsqr(err)+0.3*(1-ca.cos(da))+0.15*ca.sumsqr(U[:,k])+0.6*ca.sumsqr(du)
        cost += 20*ca.sumsqr(X[:2,N]-self.goal[:2])+8*(1-ca.cos(X[2,N]-self.goal[2]))
        cost += 0.5*ca.sumsqr(U[:,N-1])
        opti.minimize(cost)
        opti.solver('ipopt', {'print_time':False}, {'print_level':0,'sb':'yes','max_iter':150})
        self.last = None

    def solve(self, state, goal, prev):
        self.opti.set_value(self.state, state)
        self.opti.set_value(self.goal, goal)
        self.opti.set_value(self.prev, prev)
        if self.last is None:
            self.opti.set_initial(self.X, np.tile(state[:,None], (1,self.N+1)))
            self.opti.set_initial(self.U, 0)
        else:
            x,u = self.last
            x_guess = np.column_stack((x[:,1:], x[:,-1]))
            x_guess[:,0] = state
            self.opti.set_initial(self.X, x_guess)
            self.opti.set_initial(self.U, np.column_stack((u[:,1:], u[:,-1])))
        sol = self.opti.solve()
        x = sol.value(self.X)
        u = sol.value(self.U)
        self.last = (x,u)
        return u[:,0].copy(), x.copy()
