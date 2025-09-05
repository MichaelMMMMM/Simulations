import os
import glob
import mujoco
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def run_single_pendulum_feedforward_dynamics(u):
    # Trajectory length
    N = u.size
    # Initial state
    x = np.zeros(2)
    # Allocate output trajectory
    y = np.zeros(N)
    # Allocate state trajectory
    X = np.zeros((2, N+1))
    # Save initial state
    X[:,0] = x
    # Sampling period
    T = 0.04
    # Iteratively compute dynamics
    for n in range(N):
        # Fetch input sample
        un = u[n]
        # Integrate nonlinear dynamics
        dx_func = lambda t, x: dx_single_pendulum(t, x, un)
        sol = solve_ivp(dx_func, [0, T], x)
        # Extract updated state
        x = sol.y[:,-1]
        # Save output sample
        y[n] = x[0]
        # Save the state sample
        X[:,n+1] = x
    # Setup time vector
    t = np.arange(0, T*N, T)

    return y, X, t

def run_double_pendulum_feedforward_dynamics(u):
    # Number of samples
    N = u.size
    # Initial state
    x = np.zeros(4)
    # Allocate output trajectory
    y = np.zeros(N)
    # Allocate state trajectory
    X = np.zeros((4, N+1))
    # Save initial state
    X[:,0] = x
    # Sampling period
    T = 0.04
    # Iteratively compute dynamics
    for n in range(N):
        # Fetch input sample
        un = u[n]
        # Integrate nonlinear dynamics
        dx_func = lambda t, x: dx_double_pendulum(t, x, un)
        sol = solve_ivp(dx_func, [0, T], x)
        # Fetch final state
        x = sol.y[:,-1]
        # Save output sample
        y[n] = x[0]+x[2]
        # Save state sample
        X[:,n+1] = x
    # Setup time vector
    t = np.arange(0, T*N, T)
    # Return output trajectory, state trajectory, and time vector
    return y, X, t

def run_twipr_feedforward_dynamics(u):
    # Number of samples
    N = u.size
    # Initial state
    x = np.zeros(4)
    # Allocate output trajectory
    y = np.zeros(N)
    # Allocate state trajectory
    X = np.zeros((4, N+1))
    # Save initial state
    X[:,0] = x
    # State feedback
    K = np.array([-2.0553, -0.3862, -0.2784, -0.7079])
    # Sampling period
    T = 0.04
    # Iteratively compute dynamics
    for n in range(N):
        # Fetch input sample plus state feedback
        un = u[n] - np.dot(K, x)
        # Integrate nonlinear dynamics
        dx_func = lambda t, x: dx_twipr(t, x, un)
        sol = solve_ivp(dx_func, [0, T], x)
        # Fetch final state
        x = sol.y[:,-1]
        # Save output sample
        y[n] = x[0]+x[2]
        # Save state sample
        X[:,n+1] = x
    # Setup time vector
    t = np.arange(0, T*N, T)
    # Return output trajectory, state trajectory, and time vector
    return y, X, t

def run_extended_twipr_feedforward_dynamics(u):
    # Number of samples
    N = int(u.size/2)
    # Initial state
    x = np.zeros(5)
    # Allocate output trajectory
    y = np.zeros(2*N)
    # Allocate state trajectory
    X = np.zeros((5, N+1))
    # Save initial state
    X[:,0] = x
    # State feedback
    K = np.array([[-1.0415, -0.2399, -0.0762, -0.2664, -0.0089], [-0.3349, -0.0765, -0.1257, -0.3023, 0.0015]])
    # Sampling period
    T = 0.04
    # Iteratively compute dynamics
    for n in range(N):
        # Fetch input sample plus state feedback
        un = u[2*n:2*(n+1)] - np.dot(K, x)
        # Integrate nonlinear dynamics
        dx_func = lambda t, x: dx_extended_twipr(t, x, un)
        sol = solve_ivp(dx_func, [0, T], x)
        # Fetch final state
        x = sol.y[:,-1]
        # Save output sample
        y[2*n:2*(n+1)] = x[[1, 3]]
        # Save state sample
        X[:,n+1] = x
    # Setup time vector
    t = np.arange(0, T*N, T)
    # Return output trajectory, state trajectory, and time vector
    return y, X, t

def run_two_link_feedforward_dynamics(u):
    # Number of samples
    N = int(u.size/2)
    # Initial state
    x = np.zeros(4)
    # Allocate output trajectory
    y = np.zeros(2*N)
    # Allocate state trajectory
    X = np.zeros((4, N+1))
    # Save initial state
    X[:,0] = x
    # Sampling period
    T = 0.04
    # Iteratively compute dynamics
    for n in range(N):
        # Fetch input sample 
        un = u[2*n:2*(n+1)]
        # Integrate nonlinear dynamics
        dx_func = lambda t, x: dx_two_link(t, x, un)
        sol = solve_ivp(dx_func, [0, T], x)
        # Fetch final state
        x = sol.y[:,-1]
        # Save output sample
        y[2*n:2*(n+1)] = x[[1, 3]]
        # Save state sample
        X[:,n+1] = x
    # Setup time vector
    t = np.arange(0, T*N, T)
    # Return output trajectory, state trajectory, and time vector
    return y, X, t

def run_ur10e_feedforward_dynamics(u):
  # Extract trajectories of input variables
  u1 = u[0::6]
  u2 = u[1::6]
  u3 = u[2::6]
  u4 = u[3::6]
  u5 = u[4::6]
  u6 = u[5::6]

  # Initialize mujoco simulation
  model = mujoco.MjModel.from_xml_path('./scene_v2_individual_joint_controller.xml')
  data  = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)

  # Allocate output trajectory
  N = u1.size
  y = np.zeros(N*6)

  # Sampling period
  T = 0.02
  # Sample index
  n = 0
  # Run Flag
  first_run = True

  # Simulation
  while n < N:
    # Set input torque
    data.ctrl[1]  = u1[n]
    data.ctrl[3]  = u2[n]
    data.ctrl[5]  = u3[n]
    data.ctrl[7]  = u4[n]
    data.ctrl[9]  = u5[n]
    data.ctrl[11] = u6[n]

    # Iteratively integrate the mujoco simulation until a sampling period has passed
    while data.time < n*T:
      # Integrate one time step of mujoco's 0.001 sampling period
      mujoco.mj_step(model, data)
      # check for simulation overflow
      if data.time == 0.001 and first_run == False:
        print('**** simulation overflow ****')
        n = N
        break
      first_run = False

    # Save output samples and update sample index every 20ms
    if data.time >= n * T: 
      # Equilibrium point
      y0 = np.array([-1.5708, -1.5583,  1.6434, -1.5457, -1.5708,  0.])
      # Save output samples
      y[6*n:6*(n+1)] = data.qpos[0:6] - y0
      # Update sample index
      n += 1
  
  # Setup time vector
  t = np.arange(0, 0.02*N, 0.02)

  # Return output trajectory and time
  return y, t

def dx_single_pendulum(t, x, u):
    # Extract states
    a  = x[0]
    ad = x[1]   

    # Compute angular acceleration
    add = (15625000*u)/79883 - (156250*ad)/79883 - (8294355*np.sin(a))/159766

    # Return state derivative vector
    return np.array([ad, add])

def dx_double_pendulum(t, x, u):
    # Extract states
    a  = x[0]
    ad = x[1]
    b  = x[2]
    bd = x[3]

    # Compuate angular accelerations
    add = -(103645000000*bd - 103645000000*ad + 10364500000000*u - 4283908838550*np.sin(a) + 878575438080*np.sin(a + 2*b) + 18001392768*np.power(ad,2)*np.sin(2*b) + 59295000000*bd*np.cos(b) + 31465627008*np.power(ad,2)*np.sin(b) + 31465627008*np.power(bd,2)*np.sin(b) + 62931254016*ad*bd*np.sin(b))/(18001392768*np.cos(2*b) - 84398105267)
    bdd = (593220859375*bd - 207290000000*ad + 20729000000000*u + 5529809435940*np.sin(a + b) - 8567817677100*np.sin(a) - 5906884175460*np.sin(a - b) + 1757150876160*np.sin(a + 2*b) + 72005571072*np.power(ad,2)*np.sin(2*b) + 36002785536*np.power(bd,2)*np.sin(2*b) - 237180000000*ad*np.cos(b) + 355770000000*bd*np.cos(b) + 23718000000000*u*np.cos(b) + 297261061956*np.power(ad,2)*np.sin(b) + 62931254016*np.power(bd,2)*np.sin(b) + 72005571072*ad*bd*np.sin(2*b) + 125862508032*ad*bd*np.sin(b))/(36002785536*np.cos(2*b) - 168796210534)

    # Return state derivative vector
    return np.array([ad, add, bd, bdd])

def dx_twipr(t, x, u):
    # Extract states
    a  = x[0]
    ad = x[1]
    s  = x[2]
    sd = x[3]

    # Compute accelerations
    add = (72648723*np.cos(a)*np.sin(a)*np.power(ad,2) + 51180000000*u - 52943893110*np.sin(a) + 7873600000*u*np.cos(a))/(3*(24216241*np.power(np.cos(a),2) - 597160563))
    sdd = -(7*(3445049391*np.sin(a)*np.power(ad,2) + 373371200000*u + 98420000000*u*np.cos(a) - 101811996090*np.cos(a)*np.sin(a)))/(3000*(24216241*np.power(np.cos(a),2) - 597160563))

    # Return state derivative vector
    return np.array([ad, add, sd, sdd])

def dx_extended_twipr(t, x, u):
    # Extract states
    a  = x[0]
    ad = x[1]
    s  = x[2]
    sd = x[3]
    bd = x[4]

    # Extract inputs
    u1 = u[0]
    u2 = u[1]

    # Compute accelerations
    add = (72648723*np.cos(a)*np.sin(a)*np.power(ad,2) + 51180000000*u1 + 102360000000*u2 - 37680788790*np.sin(a) + 7873600000*u1*np.cos(a))/(3*(24216241*np.power(np.cos(a),2) - 597160563))
    sdd = -(7*(3445049391*np.sin(a)*np.power(ad,2) + 373371200000*u1 + 98420000000*u1*np.cos(a) + 196840000000*u2*np.cos(a) - 72460790010*np.cos(a)*np.sin(a)))/(3000*(24216241*np.power(np.cos(a),2) - 597160563))
    bdd = -(51180000000*u1 + 699520563000*u2 - 37680788790*np.sin(a) + 7873600000*u1*np.cos(a) - 24216241000*u2*np.power(np.cos(a),2) + 72648723*np.power(ad,2)*np.cos(a)*np.sin(a))/(3*(24216241*np.power(np.cos(a),2) - 597160563))

    # Return state derivative vector
    return np.array([ad, add, sd, sdd, bdd])

def dx_two_link(t, x, u):
    # Extract states
    a  = x[0]
    ad = x[1]
    b  = x[2]
    bd = x[3]

    # Extract inputs
    u1 = u[0]
    u2 = u[1]

    # Compute accelerations
    add = -(4503599627370496000*(256646631964962441054500*ad - 453602554468756328125000*bd - 25664663196496244105450000*u1 + 45360255446875632812500000*u2 + 127001509491847987200000*bd*np.cos(b) - 12700150949184798720000000*u2*np.cos(b) - 55541570146069876153881*np.power(ad,2)*np.sin(b) + 72374350214119408377369*np.power(bd,2)*np.sin(b) + 35814425676701132390400*np.power(ad,2)*np.cos(b)*np.sin(b) - 144748700428238816754738*ad*bd*np.sin(b)))/(3*(384054727512601669529402039336960000000000*np.cos(b) - 53764611377359847959799373708971212800000*np.power(np.cos(b),2) + 679355086768460334750702501523965837135433))
    bdd = -(900719925474099200*(5711086745062563786536000*bd - 984779612518969435352500*ad + 98477961251896943535250000*u1 - 571108674506256378653600000*u2 + 635007547459239936000000*ad*np.cos(b) + 635007547459239936000000*bd*np.cos(b) - 63500754745923993600000000*u1*np.cos(b) - 63500754745923993600000000*u2*np.cos(b) + 1332818611377293607033747*np.power(ad,2)*np.sin(b) - 277707850730349380769405*np.power(bd,2)*np.sin(b) + 358144256767011323904000*np.power(ad,2)*np.cos(b)*np.sin(b) + 179072128383505661952000*np.power(bd,2)*np.cos(b)*np.sin(b) + 555415701460698761538810*ad*bd*np.sin(b) - 358144256767011323904000*ad*bd*np.cos(b)*np.sin(b)))/(3*(384054727512601669529402039336960000000000*np.cos(b) - 53764611377359847959799373708971212800000*np.power(np.cos(b),2) + 679355086768460334750702501523965837135433))

    # Return state derivative vector
    return np.array([ad, add, bd, bdd])

