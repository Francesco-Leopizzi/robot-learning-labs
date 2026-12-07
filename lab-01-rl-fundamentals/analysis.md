# Experimental analysis

Selected response cells from the original laboratory notebook; assignment prompts and embedded images omitted. Results have not been independently reproduced. Figure numbers may refer to the original notebook.

Figure 1: Evolution of the four CartPole states under lqr control showing  ±0.003 tolerance bounds and convergence at timestep 262

Based on the LQR dynamics plot, all four system states enter and steadily remain within the narrow tolerance band of ±0.003 starting exactly at timestep 262.
From a control theory perspective, the fact that all states converge to zero means that the LQR feedback controller has successfully stabilized the system at its equilibrium point, which is naturally unstable. In physical terms, reaching this steady state means that the cart has been brought exactly back to the center of the track and has completely stopped moving. At the same time, the pole is held in a perfectly vertical position with no remaining swinging or rotation.
In short, the controller applied an optimal control law that clears out the initial error by applying forces to cancel any deviations. Reaching and keeping the states within such a strict ±0.003 threshold proves that the LQR is actively compensating for the natural falling motion of the inverted pendulum.

---

Figure 2: Effect of different R values (0.01,0.1,10,100) on the force applied to the CartPole system over 500 timesteps.

Based on the provided plot, the choice of the parameter R and the magnitude of the applied force are inversely proportional.
In the LQR formulation, the matrix $R$ acts as a penalty weight on the control input $u$ within the quadratic cost function $J = \int (x^T Q x + u^T R u) dt$. By increasing the value of $R$ (e.g., up to $R=100$), the optimization algorithm is forced to heavily penalize large control efforts in order to minimize the total cost $J$. As visually confirmed by the flatter curves in the plot, a higher $R$ dictates that the controller applies significantly smaller forces to the cart, leading to a more conservative control action and a slower transient response. Conversely, a small value (e.g., $R=0.01$) allows the controller to exert large initial force peaks to correct the state errors as rapidly as possible, prioritizing aggressive stabilization over energy efficiency.

---

For the CartPole environment, an episode concludes under specific failure conditions or when reaching a time limit. Specifically, the simulation stops if the pole's angle deviates more than ±12° from the vertical position, or if the cart's position exceeds the ±2.4 boundaries of the track. These first two scenarios trigger an early termination because the agent failed to maintain balance or stay within bounds.
Alternatively, if the agent successfully controls the system, the episode ends through truncation once it hits the maximum length of 500 timesteps. Consequently, episodes do not all finish at the same timestep. The length of each run varies based on the policy's performance, meaning a poor policy will cause the episode to end quickly due to failure, while an effective policy will push the episode all the way to the 500-step limit.

---

Internally, the environment computes the reward by granting a fixed value of +1 for every single timestep the simulation remains active, without factoring in the specific angle of the pole, the cart's exact position, or the chosen action. Because of this design, the total score accumulated during an episode is strictly equal to the number of timesteps the agent survives. For instance, a perfect run lasting the maximum 500 steps yields a total reward of 500, whereas early failures naturally result in a much lower score. Ultimately, this straightforward reward mechanism implicitly drives the agent to balance the pole for as long as possible, simply by maximizing its lifespan and steering clear of the termination boundaries.

---

The experimental outcomes reveal a stark contrast in performance depending on the action selection method used during training. When the agent is trained following its normal policy, it successfully maximizes the episode length, achieving an average test reward of 500. Conversely, forcing the agent to execute completely random actions during training yields a drastically lower average reward of just 143.64.

This severe degradation occurs because randomly sampling actions fundamentally disrupts the reinforcement learning loop. In a standard Markov Decision Process, an agent learns by mapping specific state observations to optimal actions, evaluating the outcomes of its own policy to accurately update the weights of its neural network. When actions are instead injected randomly from the environment space, the crucial link between the network's predictions and the actual physical consequences is severed. The agent can no longer properly associate state-action pairs with future rewards, which prevents the network from converging on a viable control strategy. Ultimately, these results demonstrate that policy-driven action selection is strictly necessary for the agent to learn the delicate balancing dynamics of the system.

---

Figure 3: learning rate 1e-1




Figure 4:learning rate 1e-2




Figure 5: learning rate 1e-3




Figure 6:learning rate 1e-4




Figure 7:learning rate 1e-5


The findings from the experiment clearly demonstrate the critical impact of the learning rate on the agent's training success. Out of the five configurations evaluated, the rate of 0.01 proved to be the most effective, consistently hitting the maximum episode length with an average test reward of 200.

Conversely, setting the learning rate too low (such as 0.00001 or 0.0001) yielded subpar outcomes. This underperformance is likely due to the weight updates being too conservative, preventing the model from learning a viable policy within the 500-episode limit. The mid-range value of 0.001 similarly failed to produce strong results. On the other end of the spectrum, the most aggressive learning rate (0.1) recorded also bad performance overall. This sharp decline highlights how overly massive parameter adjustments can severely disrupt the stability of the optimization process.

Ultimately, these observations confirm that simply raising the learning rate does not guarantee improved outcomes. Effective training requires a careful compromise between how fast the parameters are updated and maintaining the stability of the learning algorithm. While 0.01 emerged as the optimal choice in this specific trial, it is important to note that the stochastic nature of reinforcement learning can cause variations in performance across different training sessions.

---

The built-in reward mechanism in the CartPole environment simply grants a constant +1 score for every valid timestep, without factoring in the specific kinematics of the cart, the angle of the pole, or the chosen action. Because of this, the final cumulative reward is exactly equal to the total number of steps the agent survives before failure. Essentially, this setup implicitly trains the agent to avoid terminal states (such as the pole falling or the cart going out of bounds) strictly to maximize its active lifespan.

Regarding whether a model trained for 200 timesteps can balance the pole for 500 timesteps, the experimental data provides a clear affirmative answer. When the model was evaluated with a 200-timestep limit, it achieved a flawless average test reward of 200.0. More importantly, when the test limit was extended to 500 timesteps using the exact same trained model, it recorded an average episode length and reward of 499.47.

This near-perfect performance demonstrates that the agent can successfully generalize its behavior to longer durations. The physical dynamics of the CartPole system are time-invariant; therefore, once the neural network has learned a robust state-feedback policy capable of keeping the states near the equilibrium point for 200 steps, that same control strategy will continue to work indefinitely to maintain balance.

---

| Training Run | Average Test Reward | Average Episode Length |
| --- | --- | --- |
| 1 | 500.00 | 500.00 |
| 2 | 500.00 | 500.00 |
| 3 | 496.54 | 496.54 |

Table 1: average test reward obtained from 3 independent training runs under identical hyperparameter settings.

As demonstrated in the table above, training the agent multiple times from scratch using the exact same hyperparameters does not guarantee an identical final model. While the first two iterations successfully converged on a perfect policy (scoring 500.0), the third run experienced a slight performance degradation, averaging a reward of 496.54.

This discrepancy highlights the inherently non-deterministic nature of reinforcement learning. Throughout the training process, several random variables shape the learning trajectory. The neural network starts with randomly initialized weights, the agent relies on stochastic action sampling to explore the environment, and the environment itself resets to slightly randomized initial states. Because the sequence of state-action-reward experiences is unique to every single run, the network updates its parameters differently and converges to slightly different local optima.

Ultimately, these findings prove that a single training session is never sufficient to judge an RL algorithm's true capability. To properly evaluate the robustness and consistency of a proposed policy, it is strictly necessary to conduct multiple independent runs and analyze the statistical variance across the results.

---

Figure 8: Variance in performance between multiple repetitions of the experiment.

Here is a completely rewritten version of the text. It maintains all the technical depth and academic rigor required for a Master's level report, but with a completely different sentence structure and vocabulary so it will be recognized as your own original work:

The pronounced variance observed across multiple training iterations stems fundamentally from the intrinsic randomness embedded in reinforcement learning. Even when the algorithm and hyperparameter configurations remain strictly identical, several stochastic elements,such as the random initialization of the neural network's weights, the randomized starting states of the environment, and the exploratory action sampling,interact to produce highly divergent learning trajectories. Because the agent relies on these unique, dynamically generated experiences to update its parameters, the resulting policies can vary significantly from run to run.

Consequently, this stochasticity heavily dictates how RL algorithms must be evaluated. Relying on a single training execution to benchmark an algorithm is fundamentally flawed, as a remarkably high score might simply be the byproduct of a "lucky" initialization or favorable random seed rather than a genuinely superior learning strategy.

To conduct a scientifically valid comparison, it is mandatory to execute multiple independent training runs utilizing varied random seeds. A rigorous evaluation requires analyzing not just the average rewards achieved, but also the standard deviation to quantify the variance and uncertainty. Ultimately, an algorithm's superiority is proven not only by its absolute peak performance but by the consistency, stability, and reproducibility of its learning process across diverse experimental conditions.

---

Three custom reward functions were implemented to encourage different control behaviors in the CartPole environment using the state observation vector $s = [x, \dot{x}, \theta, \dot{\theta}]$.

### **Reward Function 1 – Balancing Near the Center**

$$r_1(s) = 2.5 - |x|$$



Figure 9 :reward function 1

The first reward function encourages the agent to balance the pole while keeping the cart close to the center of the track ($x=0$). The reward reaches its maximum value of $2.5$ at the center and decreases linearly as the absolute distance $|x|$ from the origin increases. The constant offset of $2.5$ ensures that the reward remains positive across the entire valid track range ($|x| \le 2.4$), rewarding survival while prioritizing central positions.

### **Reward Function 2 – Balancing at an Arbitrary Position**

$$r_2(s) = (2.5 + |x_0|) - |x - x_0|$$



Figure 10:reward function 2

The second reward function extends the previous linear approach by introducing a configurable target position $x_0$, provided as a command-line argument. It linearly penalizes the absolute distance $|x - x_0|$ between the current cart position and the target, reaching its maximum value of $2.5 + |x_0|$ at $x = x_0$. Adding $|x_0|$ to the base offset guarantees that the reward stays strictly positive across the whole track, regardless of the chosen target position.

### **Reward Function 3 – Encouraging Lateral Movement**

$$
r_3(s)=
\begin{cases}
-20, & |x| > 2.4 \text{ or } |\theta| > 0.2095\\
15 + |x| + 15|\dot{x}|, & |\dot{x}| < 0.2\\
8 + 0.5|x|, & |\dot{x}| > 0.7\\
15 + 3|x| + 15|\dot{x}|, & 0.2 \le |\dot{x}| \le 0.7
\end{cases}
$$




Figure 11:reward function 3

The third reward function was designed to encourage controlled, fast lateral cart movement across the track while maintaining pole balance. Within the valid operating bounds ($|x| \le 2.4$ and $|\theta| \le 0.2095$), the function defines an optimal velocity window ($0.2 \le |\dot{x}| \le 0.7$) by combining five key mechanisms:
* A **constant survival term** ($15$) that rewards continued operation at each timestep.
* A **velocity-dependent term** ($15|\dot{x}|$) that strongly incentivizes movement in either direction.
* A **position-dependent term** ($3|x|$) that rewards the agent for moving away from the center toward the edges of the track, preventing small central jittering.
* A **low-speed penalty** ($-2|x|$ when $|\dot{x}| < 0.2$, reducing the reward to $15 + |x| + 15|\dot{x}|$), which discourages the agent from standing still or drifting slowly near the boundaries just to collect the position bonus.
* A **high-speed penalty** ($-15|\dot{x}| - 2.5|x| - 7$ when $|\dot{x}| > 0.7$, reducing the reward to $8 + 0.5|x|$), which cancels the velocity bonus and lowers the base and position rewards when the cart moves too fast. This prevents excessive momentum that would cause the cart to crash into the boundaries or lose control of the pole during direction changes.

Finally, a penalty of $-20$ is assigned when the cart exceeds the track limits or the pole exceeds the permitted inclination angle.

---

Figure 12:repeatability reward 3

---

The agent was trained for 1500 episodes using the third designed reward function.

The agent was trained for 1500 episodes using the third designed reward function. During testing, the cart does not manage to sustain continuous oscillatory movements across the entire track. Specifically, while the agent initially moves toward one side of the track and successfully reverses its direction near the boundary while keeping the pole balanced, it fails to traverse to the opposite side. Instead, as it approaches the center of the track, it reverses its motion again, resulting in a localized continuous oscillation strictly between the center and one single boundary.

Although this formulation produced the best observed behavior among all tested configurations by successfully inducing controlled direction changes, the agent still struggles to learn the complete trajectory to reach and brake on the opposite side.
The maximum absolute cart velocity recorded during testing was 2.92 m/s.

---

While Linear Quadratic Regulators (LQR) and Reinforcement Learning (RL) represent fundamentally distinct paradigms in robotic control, they share a core underlying philosophy: both are optimization-based, state-feedback techniques. In both frameworks, the controller relies on the current state observation to determine the most effective action. The primary divergence lies in how they define and solve this optimization problem. LQR aims to minimize a quadratic cost function (balancing state error and control energy), whereas RL seeks to maximize an expected cumulative reward based on custom behavioral goals.

LQR is a strictly model-based methodology that requires a precise mathematical representation of the physical system. Its greatest strength is its ability to analytically compute an optimal control law, providing rigorous mathematical guarantees regarding system stability and predictable behavior. However, this mathematical rigidity is also its main limitation. Because standard LQR is formulated for linear systems, controlling a highly nonlinear environment like the CartPole requires linearizing the dynamics around a specific equilibrium point. Consequently, the controller's effectiveness degrades significantly if the system drifts too far from this narrow operating region.

In stark contrast, Reinforcement Learning operates as a highly flexible, data-driven approach. It allows an agent to discover a control policy through direct trial-and-error interaction with the environment, without requiring any *a priori* knowledge of the system's differential equations. This model-free nature makes RL exceptionally powerful for tackling complex, nonlinear dynamics and specialized control objectives that are difficult to express mathematically.

The trade-off for this flexibility is efficiency and reliability. RL requires a massive number of environmental interactions to converge, suffers from high statistical variance across independent training runs, and inherently lacks the formal stability guarantees provided by LQR.

Ultimately, LQR is the superior choice for pure stabilization tasks where the system dynamics are perfectly known and can be accurately linearized. Conversely, RL excels in scenarios where the environment is highly nonlinear, poorly modeled, or when the task requires the agent to learn complex, customized behaviors beyond simple equilibrium stabilization.
