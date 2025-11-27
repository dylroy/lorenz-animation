import numpy as np
import manim as mn
from manim import *
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


config.media_width = "75%"
config.verbosity = "WARNING"

print(mn.__version__)



#Lorenz's parameters for chaotic system

#Integrator function
def rk4singlestep(fun, dt, Xk, tk, sigma, rho, beta):
    """
    **Inputs: function, time step, starting x value, starting t value
    **Output: x out (the single step integration of Lorenz function at
    time tk and at xk point in space)
    """
    f1=fun(Xk,
           tk,
           sigma,rho,beta)
    f2=fun(Xk+(dt/2)*f1,
           tk+(dt/2),
           sigma,rho,beta)
    f3=fun(Xk+(dt/2)*f2,
           tk+(dt/2),
           sigma,rho,beta)
    f4=fun(Xk+dt*f3,tk+dt,
           sigma,rho,beta)
    Xout= Xk+(dt/6)*(f1*2+f2*2+f3*2+f4*2)
    return Xout

#Lorenz function
def lorenz(X, t, sigma, rho, beta):
    """
    System of Ordinary Differential Equations (ODEs). Used as input to the rk4singlestep
    function which integrates using the Runge-Kappe fourth-order scheme

    **Inputs: starting value in space (x), starting value in time (t),
    sigma (constant; Prandtl number), rho (constant; Rayleigh number),
    beta (constant; related to the aspect ratio of the convection rolls)
    **Outputs: vector of the rates of each spatial dimension (x,y,z) with
    respect to time
    """
    #X is a three-dimensional state vector where: X[1]=x, X[2]=y, X[3]=z
    dX=[
        sigma*(X[1]-X[0]),
        X[0]*(rho-X[2])-X[1],
        X[0]*X[1]-beta*X[2]
    ]
    return np.array(dX)

#Initial conditions
Xk = [-8, 8, 27]
tk = 0
Xk2 = [-7.9, 8.1, 27.1]

#Compute tranjectory
def iter(sigma, rho, beta, Xk1, Xk2):
    dt = 0.01 #Change dt here
    T = 10 #Change time here
    num_time_pts = int(T/dt)
    t = np.linspace(0, T, num_time_pts)

    X1 = np.zeros((3, num_time_pts))
    X2 = np.zeros((3, num_time_pts))

    X1[:, 0] = Xk1
    X2[:, 0] = Xk2
    Xin1=Xk1
    Xin2=Xk2
    for i in range(num_time_pts-1):
        Xout1 = rk4singlestep(lorenz, dt, Xin1, t[i], sigma, rho, beta)
        Xout2 = rk4singlestep(lorenz, dt, Xin2, t[i], sigma, rho, beta)
        X1[:, i+1] = Xout1
        X2[:, i+1] = Xout2
        Xin1=Xout1
        Xin2=Xout2
    return X1, X2

class LorenzTrajectory(ThreeDScene):
    def construct(self):

        axes = ThreeDAxes(x_range=[-25, 25, 1],
                          y_range=[-25, 25, 1],
                          z_range=[0, 50, 1]
        )

        labels = axes.get_axis_labels(
            Text("x-axis"), Text("y-axis"), Text("z-axis"))
        
        self.add(axes, labels)

        self.move_camera(phi=1.25 * PI/5,
                                    theta=2 * PI/5,
                                    zoom = 0.5
        )
        
        # title = Text("Lorenz Trajectory in 3D").scale(0.8)
        # title.to_edge(UP, buff=0.5)
        # self.play(Write(title))

        

        fsigma = 10
        frho = 28
        fbeta = round(8/3, 2)
        X1, X2 = iter(fsigma, frho, fbeta, Xk, Xk2)
        X1 = X1.T
        X2 = X2.T

        curve1 = VMobject()
        curve1.set_points_smoothly([axes.c2p(*p) for p in X1])
        curve1.set_color(YELLOW)

        group1 = VGroup(axes, curve1)

        self.play(Create(curve1), run_time=6)
        self.wait()