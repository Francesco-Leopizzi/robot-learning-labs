# Experimental analysis

Selected response cells from the original laboratory notebook; assignment prompts and embedded images omitted. Results have not been independently reproduced. Figure numbers may refer to the original notebook.

**Methodology and Exploration Schedules**

To control the CartPole-v1 system via tabular Q-learning, the continuous four-dimensional state space was quantized into a discrete grid. Action-value estimates were updated off-policy at each step using the temporal-difference (TD) backup rule with learning rate $\alpha = 0.1$ and discount factor $\gamma = 0.98$:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

To investigate the exploration-exploitation trade-off across $20,000$ training episodes, a fixed $\epsilon$-greedy policy ($\epsilon = 0.2$) was benchmarked against a decaying Greedy in the Limit with Infinite Exploration (GLIE) schedule:

$$\epsilon_k = \frac{b}{b + k}$$

Enforcing $\epsilon_{20000} = 0.1$ yields $b = \frac{0.1 \times 20000}{0.9} \approx 2222$.

**GLIE Training Dynamics and Variance**



*( Figure 1: Raw episode returns and 200-episode moving average during Q-learning training with GLIE)*

As shown in Figure 1, the agent steadily improves its balancing policy under the GLIE schedule, with the 200-episode moving average climbing from roughly $20$ steps in early episodes to over $300$ steps in later stages. Despite this clear upward trajectory, single-episode returns display high variance throughout training, alternating between the maximum cap of $500$ steps and early terminations triggered by random exploratory actions or unvisited discrete states.

**Comparative Analysis: Constant $\epsilon$ vs. GLIE**



*(Insert Figure 2: 200-episode moving average returns for constant $\epsilon = 0.2$ vs. GLIE)*

Comparing the 200-episode moving averages of the two exploration strategies (Figure 2) highlights three distinct learning phases:

* **Initial Phase (0–6,000 episodes):** Constant $\epsilon = 0.2$ learns noticeably faster early on, whereas GLIE starts at $\epsilon_0 = 1.0$ and acts almost entirely at random during the first few thousand episodes.
* **Crossover Phase (6,000–15,000 episodes):** As $\epsilon_k$ decays and exploitation increases, GLIE catches up to the constant-$\epsilon$ curve around episode $10,000$ and outperforms it between episodes $13,000$ and $15,000$.
* **Late Stage (15,000–20,000 episodes):** Neither schedule sustains a permanent advantage; both moving averages fluctuate around $300$ steps, with GLIE experiencing a slight dip in the final episodes.

Overall, both approaches successfully train the agent: a fixed $\epsilon = 0.2$ accelerates early learning, while the decaying GLIE schedule reaches higher intermediate peaks once excessive exploration subsides. However, because these results rely on a single training run per configuration and include online exploratory noise, evaluating greedy policies ($\epsilon = 0$) across multiple random seeds would be required to establish which schedule is definitively superior.

---

Under a greedy policy, the state-value function $V(s)$ is extracted by taking the maximum Q-value across all available actions for a given state, formulated as $V(s) = \max_a Q(s,a)$. Because the CartPole environment relies on four continuous state variables, we reduced the dimensionality to visualize the data in 2D. By averaging out the linear velocity of the cart and the angular velocity of the pole, the resulting heatmaps plot the estimated state values strictly as a function of pole angle and cart position.



Figure 3:value function comparison

**Heatmap Topologies**

When comparing the two heatmaps, a shared structural topology is clearly visible: the highest estimated returns are clustered in the center, while the values taper off to near-zero at the periphery.

Despite this baseline similarity, the spread of the distributions differs. The constant-epsilon approach generates a tightly constrained hotspot of high values. In contrast, the GLIE strategy yields a broader dispersion, with elevated values covering a wider array of angle and position combinations. This wider spread is likely a byproduct of GLIE's decaying exploration profile, though confirming this definitively would require deeper algorithmic analysis. Ultimately, both methods successfully capture a similar underlying state-value geometry.

**Training Progression**

The visual structure of these heatmaps evolves drastically over the course of training:
* **Pre-training (Episode 0):** The matrix would be entirely flat and uniform, as all Q-values are initialized at zero.
* **Early training (Episode 1):** The grid remains mostly empty. Only a handful of state-action pairs along the agent's single initial trajectory would show non-zero updates.
* **Mid-training (~10,000 Episodes):** A distinct structural pattern begins to materialize. Areas yielding higher expected returns become clearly distinguishable from the background, even if the values haven't fully converged to the final distributions shown in Figure 3.

**Physical and Dynamics Interpretation**

The prominent high-value cluster in the center directly reflects the mechanical realities of the environment. The middle bins correspond to states where the cart is near the track's center and the pole is nearly vertical. This physical configuration provides the agent with the maximum buffer space to maneuver left or right, allowing for optimal flexibility when applying corrective forces to maintain balance. Furthermore, the shape of the high-value region confirms that stability relies on the *coupled combination* of position and angle, rather than either variable acting independently.

Conversely, the outer edges of the heatmaps denote extreme pole inclinations or cart positions near the track boundaries. These states inherently limit the agent's ability to apply corrective actions without triggering a failure state. However, the near-zero values at the edges might also simply indicate a lack of exploration; states that are rarely visited will naturally retain their initial zero values.

Finally, it is crucial to remember that these 2D heatmaps provide an incomplete picture because the velocity metrics were averaged out. A perfectly centered cart with an upright pole could still be fractions of a second away from failure if it possesses extreme linear or angular momentum. Therefore, these plots represent aggregated value estimates rather than absolute guarantees of system stability.

---

To assess how initial Q-values shape an agent's ability to explore without stochastic mechanisms, the Q-learning algorithm was tested using a strictly greedy policy ($\epsilon = 0$). Two initialization schemes were benchmarked over 20,000 episodes while keeping the learning rate and discount factor constant: a baseline of zero ($Q_0 = 0$) and an optimistic baseline of $Q_0 = 50$.



(Figure 4: Comparison of the 200-episode moving average returns for greedy Q-learning with initial Q-values of 0 and 50)

As illustrated in Figure 4, the training trajectories diverge dramatically. The zero-initialized agent exhibits a complete failure to learn, flatlining continuously at a meager return of 9 steps. In stark contrast, priming the Q-table with a value of 50 unlocks significant performance gains, allowing the moving average to occasionally spike above the 400-step mark. Analyzing the final 200 training episodes precisely quantifies this performance gap: the optimistic agent achieves an average return of 217.65, completely overshadowing the 9.00 average of its zero-initialized counterpart.The underlying cause of the zero-initialization failure lies in the deterministic behavior of the np.argmax() function. Because all unvisited state-action pairs hold the exact same value of 0, the function systematically defaults to the first index in the array during ties. Without an $\epsilon$-greedy framework to inject randomness, the agent becomes permanently trapped in a highly suboptimal behavioral loop, blindly exploiting the same initial actions without ever sampling potentially superior alternatives.By uniformly setting $Q_0 = 50$, the agent's behavior is driven by optimistic initialization. Before any learning occurs, the agent effectively expects a massive reward from every possible decision. It is worth noting that 50 corresponds precisely to the theoretical maximum return, $1/(1 - \gamma)$, for an infinite trajectory with $+1$ step rewards and $\gamma = 0.98$. During training, non-terminal transitions keep the estimated values near this upper bound. However, when a terminal state is reached, the Q-value for that specific action is updated and drops below 50. Consequently, the unchosen actions,which still retain their optimistic 50-point prior,suddenly become mathematically superior. This penalty naturally forces the greedy policy to pivot and systematically explore unvisited state-action pairs in pursuit of those artificially high initial estimates.Ultimately, while optimistic initialization organically triggers exploration and vastly outperforms zero-initialization under a purely greedy regime, it does not guarantee a fully robust policy. The persisting fluctuations and stark drops in the optimistic training curve highlight that starting with high priors is not a complete substitute for dedicated exploration schedules, as learning remains partially unstable.

---

While traditional Q-learning relies on discrete tabular representations, the algorithm can indeed be extended to environments featuring continuous state spaces through the use of function approximation. Because a continuous domain fundamentally contains an infinite number of possible states, constructing and maintaining a discrete lookup table for every specific state-action pair becomes computationally impossible.To overcome this dimensionality limitation, the standard Q-table is replaced by a parameterized function approximator. By introducing a set of trainable parameters or weights, denoted as $\mathbf{w}$, the action-value function can be modeled continuously as $Q(s,a;\mathbf{w})$.A prominent and highly successful implementation of this approach is Deep Q-Learning (DQN). In the DQN architecture, a neural network acts as the function approximator, taking continuous state observations directly as input and outputting the estimated Q-values for all available actions. The primary advantage of replacing the table with a neural network is generalization: rather than relying on exact discrete matches, the agent can interpolate from its training experience to accurately evaluate and react to novel, previously unvisited states.

---

Standard Q-learning is fundamentally incompatible with continuous action spaces due to the algorithm's structural reliance on maximization operators. The core issue arises during the computation of the temporal-difference (TD) target, which specifically requires evaluating the term:$$\max_{a'} Q(s',a')$$In a discrete environment, solving this term is trivial: the agent simply iterates through a finite lookup table or array of outputs to identify the highest Q-value. However, in a continuous action space, the set of possible actions is infinite. Consequently, performing an exhaustive search to find the true mathematical maximum becomes computationally intractable, effectively turning every single TD update step into a complex optimization problem of its own.This exact same computational hurdle compromises the policy execution phase. Whenever the agent attempts to select the optimal greedy action for a given state, it must compute $\arg\max_a Q(s,a)$, which again requires searching an infinite continuum of possibilities to find the maximizing action.To circumvent this limitation, practitioners typically rely on two distinct workarounds. The simplest, albeit naive, approach is to artificially discretize the continuous action space into a finite grid (similar to state binning). A much more robust and modern solution involves abandoning pure value-based methods in favor of Actor-Critic architectures, such as the Deep Deterministic Policy Gradient (DPG) algorithm. In these frameworks, a dedicated "actor" neural network is trained to directly output the continuous action, entirely bypassing the need to compute the problematic $\max$ operator.

---

Three variants of the REINFORCE algorithm were implemented for the continuous-action CartPole environment: basic REINFORCE without baseline, REINFORCE with a constant baseline, and REINFORCE with normalized discounted returns.

The training performance of each variant was evaluated over 1,000 episodes, using episode returns and a 100-episode moving average.

**1. Basic REINFORCE – Without Baseline**



*Figure 1. Training returns and 100-episode moving average for basic REINFORCE.*

The agent exhibits limited learning during the first 500 episodes, with average returns remaining approximately between 10 and 15. After around 600 episodes, performance starts improving significantly, and the moving average reaches approximately 120 before declining to around 85 near the end of training.

These results suggest that basic REINFORCE can learn an effective policy, but its training process is relatively slow and unstable, consistent with the high variance of the policy-gradient estimator.

**2. REINFORCE – Constant Baseline**



*Figure 2. Training returns and 100-episode moving average for REINFORCE with a constant baseline.*

The implementation of a static baseline ($b = 20$) significantly enhances the overall training trajectory compared to the standard REINFORCE algorithm.

During the initial learning phase, spanning the first 450 episodes, the rolling average demonstrates a steady, progressive climb, reaching roughly 170. Shortly after the 500-episode mark, the agent's learning experiences a sharp acceleration, rapidly propelling the moving average past 450 by episode 650.

This peak is followed by a temporary degradation in performance, with the average dropping to about 310. However, the agent successfully recovers in the concluding stages of training, stabilizing with a final moving average near 475. Furthermore, a substantial number of individual runs hit the absolute maximum score of 500, proving the policy's frequent capacity to sustain balance for the full duration of an episode.

Overall, these empirical observations confirm that adding a fixed baseline yields more effective gradient updates than the vanilla approach. Nevertheless, the pronounced dips and recoveries throughout the run highlight that while a constant baseline mitigates variance, it does not entirely eradicate the inherent instability of the training process.

**3. REINFORCE – Normalized Discounted Returns**



*Figure 3. Training returns and 100-episode moving average with normalized discounted returns.*

The normalization of discounted returns also produces a significant improvement compared with basic REINFORCE.

After approximately 200 episodes, the moving average begins increasing, reaching around 280 near episode 470. However, the learning process remains unstable, with several declines and subsequent recoveries.

During the final stages of training, the moving average reaches approximately 430 before decreasing to around 360 at the end. Several individual episodes achieve the maximum return of 500.

Therefore, normalization allows the agent to learn a highly effective policy, although its performance remains less consistent than in the constant-baseline experiment.

**Overall Comparison**

The results highlight the potential benefits of modifying the returns used in policy-gradient updates.

Basic REINFORCE exhibits slower learning and lower final performance. Introducing a constant baseline produces the strongest and most consistent results in this experiment, while normalized discounted returns also achieve high returns but with greater fluctuations.

The baseline can reduce the variance of the policy-gradient estimator, whereas normalization additionally controls the scale of the return weights used in the updates.

However, these findings are based on individual training runs and should not be interpreted as evidence that the constant-baseline approach is universally superior. Different random initializations and sampled trajectories may lead to different outcomes. Multiple runs with different random seeds would be required for a more reliable comparison.

---

Optimizing the Baseline in Policy Gradient EstimationIn policy gradient methods like REINFORCE, the primary theoretical purpose of introducing a baseline is to reduce the variance of the gradient estimator without introducing bias. It is crucial to note that the baseline does not alter the environment's underlying reward function, nor does it change the expected value of the policy update; it merely increases the statistical efficiency of the learning process.To achieve meaningful variance reduction, a robust baseline must accurately reflect the expected discounted returns observed during training. By centering the empirical returns around this expected average, the algorithm can cleanly differentiate between trajectories that yield better-than-average outcomes (which receive positive reinforcement) and those that underperform (which are penalized).In the context of this specific experiment, a constant baseline of $b = 20$ was deployed as a preliminary reference point. However, relying on a static, pre-defined value is rarely the optimal strategy. The most appropriate baseline is inherently tied to the actual distribution of returns, which naturally shifts and evolves as the agent's policy improves over time. If a constant baseline is poorly calibrated to these empirical returns, it fails to provide meaningful variance reduction and can, counterproductively, increase the variance of the gradient estimator. A more rigorous methodological approach would involve systematically sweeping multiple baseline values or dynamically estimating a reference point from the rolling training data.Ultimately, the most sophisticated and effective approach transcends constant values altogether. Implementing a state-dependent baseline—such as an approximation of the state-value function, $V(s)$—provides a highly granular and accurate reference. This ensures that the agent evaluates the quality of its actions not against a global average, but relative to the specific starting conditions of the current state, thereby maximizing the efficiency of the policy update.

---

Incorporating a baseline fundamentally alters how discounted returns are weighted during the policy-gradient update. By substituting the raw return $G_t$ with the advantage estimate $(G_t - b)$, the REINFORCE algorithm evaluates actions relative to a specific reference point rather than absolute values. Consequently, actions that yield returns above the baseline receive a positive gradient push, reinforcing their selection, whereas actions falling short of the baseline are actively penalized, decreasing their future probability. From a theoretical standpoint, as long as this baseline is independent of the action taken, it successfully minimizes the variance of the gradient estimator without altering its expected value (maintaining an unbiased update).   In our experimental trials, deploying REINFORCE with a fixed baseline of $b = 20$ yielded a noticeably more stable and progressive learning curve compared to the standard, baseline-free implementation, ultimately reaching higher average returns. This empirical result closely aligns with the theoretical premise that reducing variance leads to greater learning efficiency.Furthermore, the variant employing normalized returns outperformed both previous configurations in terms of final training performance. By subtracting the mean of the episode's returns and dividing by their standard deviation, this technique automatically centers the reward signals around zero while tightly controlling their scale. However, it is crucial to note a theoretical caveat regarding this approach: unlike a strict action-independent constant, applying normalization on a per-episode basis mathematically depends on the trajectory itself, which inadvertently introduces bias into the gradient estimation.Ultimately, while these findings strongly indicate that scaling and centering policy updates accelerate convergence, the inherent stochasticity of reinforcement learning must be considered. Because these observations stem from single training runs, the performance gains cannot be definitively and exclusively attributed to the baseline mechanism alone without broader statistical validation.

---

Transitioning a reinforcement learning policy from a simulated environment to a tangible physical system introduces critical safety and operational hazards, particularly when the action space is continuous and unbounded. In the specific context of the CartPole problem, the action output directly dictates the mechanical force applied to the cart. If the control algorithm operates without strict upper and lower saturation limits, the agent may mathematically request arbitrarily huge force commands merely to correct minor pendulum imbalances. On real-world hardware, attempting to execute such unconstrained signals would almost certainly result in catastrophic actuator overload, severe mechanical stress, hazardous and unpredictable dynamic responses, and highly inefficient power consumption.This risk to the physical hardware is fundamentally exacerbated by the naive design of the reward function. Assigning a uniform $+1$ reward strictly for each timestep of survival conditions the agent to prolong the episode at any physical cost. Because this objective function is entirely blind to the magnitude of the applied actions, it imposes no penalty for aggressive, erratic, or mechanically abusive control strategies.Consequently, a policy optimized strictly for survival duration may achieve flawless scores within the frictionless vacuum of a simulation, while remaining dangerously unfeasible to deploy in reality. Ultimately, maximizing pure survival time is a thoroughly insufficient metric for ensuring safe, durable, and energy-efficient control on a real mechatronic system.

---

To address the inherent risks of unbounded continuous action spaces without enforcing rigid clipping thresholds, one can reshape the environmental reward function to organically penalize unsafe or inefficient behaviors. A highly effective strategy involves subtracting a quadratic penalty proportional to the magnitude of the applied action. By redefining the reward at each timestep as:$$r_t = 1 - \lambda a_t^2$$where the scaling factor $\lambda$ dictates the severity of the penalty, the agent is mathematically incentivized to maintain equilibrium using the minimal required force. This directly translates to reduced energy consumption and lower mechanical stress on the actuators, seamlessly blending the primary survival objective with operational efficiency.To further refine the control policy and ensure mechanical safety, an additional penalty can be imposed on the rate of change of the control signal (i.e., jerk or high-frequency oscillations). Expanding the reward function to include this temporal element yields:$$r_t = 1 - \lambda a_t^2 - \beta(a_t - a_{t-1})^2$$This $\beta$-weighted term introduces a temporal smoothing factor that actively discourages abrupt, violent shifts in applied force, guiding the agent toward much smoother and more predictable control trajectories.The primary theoretical advantage of this reward-shaping approach is its flexibility: the agent is still permitted to execute a massive action if it is the only viable way to prevent an imminent failure, provided the survival reward heavily outweighs the momentary magnitude penalty. However, it is crucial to recognize that reward penalties act merely as soft behavioral guidelines, not absolute mathematical bounds. For actual real-world deployment, algorithmic reward shaping must always be coupled with independent, low-level hardware safety mechanisms to guarantee physical integrity in edge cases.

---

Yes, policy gradient methods such as REINFORCE can be applied to environments with discrete action spaces.

The main difference concerns the representation of the stochastic policy. In continuous action spaces, the policy can be modeled using a Gaussian distribution, whereas in discrete action spaces, a categorical distribution can be used.

For example, in the original CartPole environment, the neural network can output probabilities for the two available actions through a Softmax function. Actions are then sampled from the resulting categorical distribution.

The REINFORCE update rule remains unchanged:

$$\nabla_\theta J(\theta)\approx\sum_t G_t\nabla_\theta\log\pi_\theta(a_t|s_t)$$

The algorithm only requires the log-probability of the selected action and its gradient with respect to the policy parameters. Therefore, the action itself does not need to be differentiable.

Consequently, no fundamental step of the REINFORCE algorithm becomes problematic in discrete action spaces. Only the policy distribution and the corresponding action-sampling procedure need to be adapted.
