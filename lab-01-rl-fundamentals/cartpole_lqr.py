"""
    Robot Learning
    Exercise 1

    Linear Quadratic Regulator

    Polito A-Y 2026-2027
"""
import gymnasium as gym
import numpy as np
from scipy import linalg     # get riccati solver
import argparse
import matplotlib.pyplot as plt
import sys
from utils import get_space_dim, set_seed
import pdb 
import time

# Parse script arguments
def parse_args(args=sys.argv[1:]):
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="CartPole-v1",
                        help="Environment to use")
    parser.add_argument('--seed', default=0, type=int, help='Random seed')
    parser.add_argument("--time_sleep", action='store_true',
                        help="Add timer for visualizing rendering with a slower frame rate")
    parser.add_argument("--mode", type=str, default="control",
                        help="Type of test ['control', 'multiple_R']")
    return parser.parse_args(args)

def linerized_cartpole_system(mp, mk, lp, g=9.81):
    mt=mp+mk
    # state matrix
    # a1 = 0
    a1 = (g*mp)/((mk + mp)*(mp/(mk + mp) - 4/3))
    a2 = - g /(lp*((mp/mt)-4/3))
    
    A = np.array([[0, 1, 0,  0],
                  [0, 0, a1, 0],
                  [0, 0, 0,  1],
                  [0, 0, a2, 0]])

    # input matrix
    # b1 = 1/mt
    b1 = -(mp/(mt*(mp/mt - 4/3)) - 1)/mt
    b2 = 1 / (lp*mt*((mp/mt)-4/3))
    B = np.array([[0], [b1], [0], [b2]])
    
    return A, B

def optimal_controller(A, B, R_value=1):
    R = R_value*np.eye(1, dtype=int)  # choose R (weight for input)
    Q = 5*np.eye(4, dtype=int)        # choose Q (weight for state)
   # solve ricatti equation
    P = linalg.solve_continuous_are(A, B, Q, R)

    # calculate optimal controller gain
    K = np.dot(np.linalg.inv(R),
            np.dot(B.T, P))
    return K

def apply_state_controller(K, x):
    # feedback controller
    # K is 1x4, so Kx is a length-1 array; the controller needs a scalar force
    u = np.asarray(-np.dot(K, x)).item()   # u = -Kx
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left

def multiple_R(env, mp, mk, l, g, time_sleep=False, terminate=True):
    """
    Vary the value of R within the range [0.01, 0.1, 10, 100] and plot the forces 
    """
    R=[0.01,0.1,10,100]
    plt.figure(figsize=(10,6))

    for j in range(len(R)):
        forces=[]
        seed=0

        test_env=gym.make(env.spec.id,render_mode='human')
        obs, _ = test_env.reset(seed=seed)    # Reset the environment for a new episode
            
        A, B = linerized_cartpole_system(mp, mk, l, g)
        K = optimal_controller(A, B,R[j])    # Re-compute the optimal controller for the current R value

        for i in range(500):
        
                
            # get force direction (action) and force value (force)
            action, force = apply_state_controller(K, obs)
                
            # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
            abs_force = abs(float(np.clip(force, -10, 10)))

            forces.append(force)
                
            # change magnitute of the applied force in CartPole
            test_env.unwrapped.force_mag = abs_force

            # apply action
            obs, reward, terminated, truncated, _ = test_env.step(action)
        
            done = terminated or truncated    
            if terminate and done:
                print(f'Terminated after {i+1} iterations.')
                break
        test_env.close()

        
        if forces[0]> 0:
            forces=np.array(forces)
            forces= -forces
        
        #plot
        plt.plot(forces,label=f"R = {R[j]}")
    plt.xlabel('time step')
    plt.ylabel('force')
    plt.title('LQR-effect of R')
    plt.legend()
    plt.grid(True)
    plt.show()
        

    return

def control(env, mp, mk, l, g, time_sleep=False, terminate=True, seed=None):
    """
    Control using LQR
    """

    obs, _ = env.reset(seed=seed)    # Reset the environment for a new episode
    obs_state=[]
    
    A, B = linerized_cartpole_system(mp, mk, l, g)
    K = optimal_controller(A, B)    # Re-compute the optimal controller for the current R value

    for i in range(1000):

        env.render()
        if time_sleep:
            time.sleep(.1)
        
        # get force direction (action) and force value (force)
        action, force = apply_state_controller(K, obs)
        
        # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
        abs_force = abs(float(np.clip(force, -10, 10)))
        
        # change magnitute of the applied force in CartPole
        env.unwrapped.force_mag = abs_force

        # apply action
        obs, reward, terminated, truncated, _ = env.step(action)

        obs_state.append(obs)

        done = terminated or truncated
        
        if terminate and done:
            print(f'Terminated after {i+1} iterations.')
            break

    obs_state=np.array(obs_state)

    treshold=0.003

    for i in range(len(obs_state)):
        if np.all(np.abs(obs_state[i:,:])<=treshold):
            print(f'all state converge from timestep{i}')
            break
    else:
        print('states did not converge within the recorded timesteps')

    #plot

    plt.figure(figsize=(10,6))
    plt.plot(obs_state[:,0],label='position')
    plt.plot(obs_state[:,1],label='velocity')
    plt.plot(obs_state[:,2],label='angle')
    plt.plot(obs_state[:,3],label='angle velocity')
    plt.xlabel('time step')
    plt.ylabel('state variable')
    plt.title('LQR cart pole')
    plt.legend()
    plt.grid(True)
    plt.show()

    

# The main function
def main(args):
    # Create a Gymnasium environment (CartPole-v1)
    env = gym.make(args.env, render_mode="human")

    # Get dimensionalities of actions and observations
    action_space_dim = get_space_dim(env.action_space)
    observation_space_dim = get_space_dim(env.observation_space)

    # Print some stuff
    print("Environment:", args.env)
    print("Observation space dimensions:", observation_space_dim)
    print("Action space dimensions:", action_space_dim)

    set_seed(args.seed)    # seed for reproducibility

    pole = env.unwrapped
    mp, mk, l, g = pole.masspole, pole.masscart, pole.length, pole.gravity

    if args.mode == "control":
        control(env, mp, mk, l, g, args.time_sleep, terminate=True, seed=args.seed)
    elif args.mode == "multiple_R":
        multiple_R(env, mp, mk, l, g, args.time_sleep, terminate=True)

    env.close()

# Entry point of the script
if __name__ == "__main__":
    args = parse_args()
    main(args)

