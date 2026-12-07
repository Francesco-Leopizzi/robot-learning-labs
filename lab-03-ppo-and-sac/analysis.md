# Experimental analysis

Selected response cells from the original laboratory notebook; assignment prompts and embedded images omitted. Results have not been independently reproduced. Figure numbers may refer to the original notebook.

##### **1. Benchmark Setup and Data Processing**

Both **Proximal Policy Optimization (PPO)** and **Soft Actor-Critic (SAC)** were evaluated on `ContinuousCartPole-v0` using Stable-Baselines3 under matched nominal training budgets and network architectures:

* **Algorithms & architecture:** PPO and SAC using `MlpPolicy` with a learning rate of `0.0003`.
* **Training budget & seeds:** 25,000 nominal timesteps repeated across 3 random seeds (`0`, `1`, `2`), with SAC configured at `gradient_steps = -1`.
* **Evaluation protocol:** 100 deterministic episodes per seed via `evaluate_policy()`.

Training curves were derived directly from the `Monitor` logs after filtering out the 100 post-training evaluation episodes. Episode returns were smoothed via a 20-episode rolling mean before computing the cross-seed mean and standard deviation. Because PPO finishes its active rollout before terminating, its effective interaction count reaches 26,624 timesteps against SAC's exact 25,000; to keep the sample-efficiency comparison fair, the timestep axis is capped at the shared 25,000-step horizon. For the wall-clock analysis, curves rely on the actual timestamps recorded by the `Monitor` (which also capture pre-training initialization overhead) rather than linear time interpolation, and each curve terminates as soon as the fastest seed completes so that every plotted point reflects all three runs.

#####**2. Overall Performance and Runtime Comparison**

| Algorithm | Final Deterministic Reward (mean ± std) | Wall-Clock Training Time [s] (mean ± std) |
| :--- | :---: | :---: |
| **PPO** | 500.00 ± 0.00 | 20.23 ± 0.98 |
| **SAC** | 273.23 ± 79.52 | 404.74 ± 55.04 |

*Table 1 — Deterministic evaluation return (100 episodes per seed) and total measured training duration across three seeds.*

The aggregate results point to a clear advantage for PPO across every final metric: it consistently hits the environment's maximum return of 500.00 with zero variance across seeds, whereas SAC averages 273.23 with substantial spread (± 79.52). On the computational side, the gap is even wider, with SAC requiring roughly **20 times** the wall-clock time of PPO to process the same nominal timestep budget.

Two nuances help interpret these numbers accurately. First, PPO exhibits tight reproducibility not only in final score but also in runtime (± 0.98 s, under 5% of its mean), whereas SAC displays pronounced variance in both return and execution time (± 55.04 s). That said, hitting the 500.00 ceiling can conceal subtle qualitative differences among the three converged PPO policies. Second, the gap between the scores in Table 1 and the endpoints of the training plots stems from the evaluation regime: the curves track rolling averages gathered online while the agents are still learning and exploring, whereas Table 1 reflects the final policies operating deterministically.

##### **3. Sample Efficiency and Stability Across Timesteps**



*Figure 1 — Smoothed episode reward (20-episode moving average) versus environment timesteps; shaded bands denote mean ± standard deviation across three seeds.*

Tracking performance against environment interactions reveals three distinct regimes:

* **Early SAC lead (0 – 11,000 timesteps):** SAC extracts useful control behavior far more rapidly at the outset, passing a reward of 200 at roughly 6,000 timesteps and forming an initial plateau around 240–243 between 8,500 and 11,000 timesteps. Over the same span, PPO progresses gradually, remaining below 50 until roughly 6,500 timesteps and reaching only 85–90 by the 10,000-step mark. This early sample-efficiency gap aligns with the core algorithmic difference: as an *off-policy* method, SAC stores past transitions in a replay buffer and reuses them repeatedly, while *on-policy* PPO discards older data and updates solely from fresh trajectories.
* **Mid-training dip and crossover (11,000 – 16,000 timesteps):** Beyond 11,000 timesteps, SAC's average return declines noticeably to a trough of roughly 168–170 near 16,000 timesteps. PPO instead maintains a steady, nearly monotonic climb, overtaking SAC right around **15,000 timesteps** at a reward near 175 and crossing 200 shortly after (16,000–16,500 timesteps).
* **Late divergence and seed dispersion (16,000 – 25,000 timesteps):** In the closing stretch, PPO continues upward to a final smoothed mean of roughly 323 with a moderate uncertainty band (≈ 270–375). SAC recovers to approximately 270, yet its shaded band widens dramatically (≈ 185–355), signaling strong disagreement across seeds.

PPO's steady trajectory is consistent with its clipped surrogate objective, which bounds policy shifts and guards against destructive updates. Conversely, SAC's entropy regularization continuously encourages stochastic exploration; in a low-dimensional stabilization task like continuous CartPole, where fine-grained deterministic control suffices for maximal return, persistent exploration can hinder online rewards. Furthermore, the widening variance late in SAC's run—mirrored by the ± 79.52 evaluation standard deviation—points to heightened sensitivity to early exploration histories, replay buffer composition, and twin-critic estimation dynamics.

##### **4. Wall-Clock Efficiency and Computational Cost**



*Figure 2 — Smoothed episode reward versus elapsed wall-clock time from Monitor timestamps; curves end when the shortest seed finishes.*

Viewing learning progress against actual elapsed time reverses SAC's initial advantage completely. PPO rises almost vertically, crossing an average reward of 200 in roughly 14–15 seconds and terminating near 19 seconds around a smoothed mean of 295–300 (with its upper band surpassing 350). At that same 20-second mark, SAC is still below a reward of 40. SAC does not reach 200 until roughly 85 seconds, peaks near 246 between 120 and 135 seconds, dips to approximately 170 across the 235–270 second window, and finishes the shared observation horizon at roughly 233 around 335 seconds (well short of its 404.74-second cross-seed mean runtime).

This twentyfold computational disparity stems from both architecture and update schedule:

1. **Per-step update overhead:** Each optimization step in SAC updates an actor network, two critic networks, their corresponding target networks, and the entropy temperature coefficient.
2. **Update-to-data ratio:** Setting `gradient_steps = -1` forces SAC to execute one gradient update for every environment timestep collected. PPO instead gathers full rollouts in batches and runs minibatch epochs over them, keeping wall-clock overhead markedly lower under this setup.


Within `ContinuousCartPole-v0` and the tested hyperparameter regime, SAC's early sample efficiency is outweighed by its heavy computational footprint and cross-seed instability, making PPO the stronger overall choice in terms of deterministic return, runtime speed, and repeatability. Because this study relies on three seeds and a fixed configuration on a relatively simple control task, these outcomes should not be generalized unconditionally: higher-dimensional continuous environments, longer training horizons, or dedicated hyperparameter tuning for SAC could shift the trade-off substantially.

---

##### **1. Sweep Design and Consolidated Results**

Hyperparameter sensitivity on `ContinuousCartPole-v0` was evaluated via four one-factor-at-a-time (OFAT) sweeps—two for PPO (`learning_rate` and `n_steps`) and two for SAC (`learning_rate` and `tau`). In each sweep, three candidate values were tested across three independent random seeds (`0`, `1`, `2`) while keeping all remaining hyperparameters at their defaults. PPO runs used a 25,000-timestep budget, whereas SAC runs were extended to 50,000 timesteps because Task 1 showed that SAC had not yet converged within 25,000 interactions; keeping the budget fixed within each sweep preserves fair intra-sweep comparisons. Learning curves plot the cross-seed mean ± standard deviation, and final performance was measured deterministically over 100 episodes per seed.

| Algorithm | Budget (steps) | Hyperparameter | Tested Value | Final Reward (mean ± std) | Training Time [s] (mean ± std) | Max–Min Mean Spread |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **PPO** | 25,000 | `learning_rate` | `0.0001` | 375.37 ± 52.15 | 21.13 ± 0.18 | **124.63** |
| **PPO** | 25,000 | `learning_rate` | `0.0003` | 500.00 ± 0.00 | 27.94 ± 10.65 | — |
| **PPO** | 25,000 | `learning_rate` | `0.0010` | 500.00 ± 0.00 | 20.53 ± 0.30 | — |
| **PPO** | 25,000 | `n_steps` | `512` | 366.35 ± 147.42 | 21.92 ± 1.54 | **129.68** |
| **PPO** | 25,000 | `n_steps` | `1024` | 487.21 ± 18.09 | 19.66 ± 0.15 | — |
| **PPO** | 25,000 | `n_steps` | `2048` | 496.03 ± 4.22 | 20.29 ± 0.79 | — |
| **SAC** | 50,000 | `learning_rate` | `0.0001` | 401.46 ± 72.06 | 874.01 ± 33.09 | **47.54** |
| **SAC** | 50,000 | `learning_rate` | `0.0003` | 438.98 ± 86.29 | 907.45 ± 57.62 | — |
| **SAC** | 50,000 | `learning_rate` | `0.0010` | 449.00 ± 72.12 | 749.93 ± 32.37 | — |
| **SAC** | 50,000 | `tau` | `0.001` | 230.68 ± 69.11 | 1084.88 ± 41.92 | **269.32** |
| **SAC** | 50,000 | `tau` | `0.005` | 500.00 ± 0.00 | 2036.15 ± 1548.02 | — |
| **SAC** | 50,000 | `tau` | `0.020` | 500.00 ± 0.00 | 1363.25 ± 790.65 | — |

*Table 1 — Consolidated deterministic evaluation returns (100 episodes per seed), wall-clock runtimes, and mean-reward spreads across all four hyperparameter sweeps.*


##### **2. On-Policy Sensitivity: PPO (`learning_rate` vs. `n_steps`)**



*Figure 1 — PPO training curves across learning rates (mean ± std over three seeds).*



*Figure 2 — PPO training curves across rollout lengths `n_steps` (mean ± std over three seeds).*

Although `learning_rate` and `n_steps` produce very similar spreads in PPO's final deterministic mean return (124.63 vs. 129.68 points), they alter the optimization dynamics in fundamentally different ways:

* **Convergence speed governed by `learning_rate`:** The three learning-rate curves remain cleanly separated and monotonically ordered throughout training. Setting `learning_rate = 0.001` drives the steepest climb, passing a smoothed reward of 200 near 12,500 timesteps and finishing around 470, whereas `0.0003` crosses 200 near 15,500 timesteps and finishes around 374. Both configurations converge to the maximum deterministic evaluation return of 500.00 ± 0.00 across all three seeds. By contrast, `0.0001` restricts parameter step sizes too severely, crossing 200 only after 21,500 timesteps, ending near 225 online, and dropping to 375.37 ± 52.15 in final evaluation. Because PPO clips the surrogate objective, larger step sizes like `0.001` accelerate sample efficiency without triggering policy collapse in this range—though clipping cannot guarantee stability for arbitrarily large rates.
* **Update frequency vs. estimation stability governed by `n_steps`:** Varying the rollout buffer length triggers a pronounced ranking reversal over time. Short rollouts (`n_steps = 512`) perform frequent policy updates and lead early on—passing 200 around 9,500 timesteps and peaking near 260 around 15,000–17,500 steps—before deteriorating into a sharp dip (205 at 20,000 steps) with wide cross-seed dispersion. This instability carries straight into deterministic testing, yielding the weakest PPO result (366.35 ± 147.42). Conversely, `n_steps = 2048` starts slowest (staying below 100 until ~10,500 steps) but climbs almost monotonically, overtaking both `512` and `1024` around 18,000 timesteps to finish highest online (362) and in final evaluation (496.03 ± 4.22), closely followed by `1024` (487.21 ± 18.09). Mechanistically, longer rollouts gather broader state–action coverage prior to each optimization phase, producing lower-variance advantage estimates, whereas shorter rollouts overfit more easily to recent, noisy trajectories. Notice also that online curve values remain below deterministic evaluation scores because training curves reflect stochastic exploration rather than greedy policy execution.


##### **3. Off-Policy Sensitivity: SAC (`learning_rate` vs. `tau`)**



*Figure 3 — SAC training curves across learning rates over 50,000 timesteps (mean ± std over three seeds).*



*Figure 4 — SAC training curves across target-update coefficients `tau` over 50,000 timesteps (mean ± std over three seeds).*

Within SAC, sensitivity is overwhelmingly dominated by `tau`, while `learning_rate` shapes mid-to-late training trajectories more strongly than final deterministic averages:

* **Non-monotonic adaptation under `learning_rate`:** All three learning rates track almost identically through the initial ramp up to ~200 at 6,500 timesteps before diverging. With `0.001`, SAC first suffers a pronounced trough down to ~148 near 14,000 timesteps, then surges rapidly past the other settings around 22,000 steps and plateaus tightly near 490–495 from 35,000 steps onward. The intermediate value (`0.0003`) lingers near 220–245 until ~24,000 steps before accelerating late to ~465, whereas `0.0001` stalls near 280–320 for much of the run and reaches only ~355 with wide uncertainty. Because SAC updates both the actor and twin critics from a shared replay buffer, an overly small step size delays critic value tracking, while a larger step size enables faster late-stage convergence at the cost of sharper mid-run oscillations. Notably, even though the `0.001` training curve ends near 492 with narrow spread, deterministic evaluation returns remain sub-maximal with high cross-seed variance across all three settings—401.46 ± 72.06 (`0.0001`), 438.98 ± 86.29 (`0.0003`), and 449.00 ± 72.12 (`0.001`)—yielding a relatively modest 47.54-point mean spread.
* **Critical bottleneck in target tracking (`tau`):** Across all four sweeps, `tau` produces the widest performance swing (269.32 points). The parameter sets the Polyak averaging rate of the target critic networks:

  $$\theta_{\text{target}} = \tau \theta + (1 - \tau)\theta_{\text{target}}$$

  When `tau = 0.001`, target parameters lag far behind the active critics, stalling the online reward flat between roughly 150 and 200 for most of the 50,000 timesteps and limiting final deterministic return to 230.68 ± 69.11. Increasing `tau` to `0.005` or `0.02` allows the target networks to track evolving Q-values effectively: despite non-monotonic mid-training dips (around 20,000–28,000 timesteps), both configurations climb steadily in the second half (`0.02` reaching ~498 online and `0.005` reaching ~467) and achieve a flawless 500.00 ± 0.00 in final deterministic evaluation. Faster target updates carry a theoretical risk of bootstrapping instability if pushed too high, yet within the tested range `0.02` remains just as reliable in final return as `0.005` while learning slightly faster near the end.


##### **4. Comparative Robustness, Experimental Caveats, and Takeaways**

Comparing the two algorithms side by side reveals a clear robustness advantage for PPO across the tested parameter ranges. Even in its worst configuration (`n_steps = 512`), PPO retains a mean return of 366.35—well above SAC's worst outcome of 230.68 at `tau = 0.001`—while all remaining moderate-to-high PPO settings land between 487 and 500 with minimal variance and steady ~20-second runtimes. SAC, by contrast, couples several interdependent mechanisms (actor, twin critics, soft-updated target networks, replay buffer, and entropy regularization); mistuning a single element such as `tau` propagates through the entire value-estimation loop, severely degrading performance. PPO's simpler on-policy updates combined with surrogate clipping buffer the algorithm more effectively against suboptimal tuning.

Three methodological caveats should qualify these findings:

1. **Unequal interaction budgets and tested intervals:** SAC was granted twice PPO's timestep budget (50,000 vs. 25,000), and observed sensitivity depends heavily on the specific intervals chosen for each parameter.
2. **Run-to-run variability across identical defaults:** Repeating the same nominal default configuration in separate sweeps did not produce identical numbers—PPO (`lr = 0.0003`, `n_steps = 2048`) scored 500.00 ± 0.00 in the learning-rate sweep versus 496.03 ± 4.22 in the `n_steps` sweep, while SAC (`lr = 0.0003`, `tau = 0.005`) scored 438.98 ± 86.

---

### 1. Problem Formulation and Training Protocol

To assess how on-policy and off-policy continuous-control methods scale to higher task complexity, PPO and SAC were evaluated on `LunarLander-v3` with continuous actions. Compared to `ContinuousCartPole-v0`, this environment introduces multi-dimensional actuation (main and lateral thrusters) and requires simultaneous regulation of position, linear velocity, tilt angle, and angular velocity to execute a smooth touchdown.

Given the greater difficulty of the control problem, the interaction budget was increased from 25,000 timesteps (Task 1) to **300,000 timesteps**, repeated over three independent random seeds (0, 1, 2). Both agents used default Stable-Baselines3 architectures (`MlpPolicy`) without environment-specific hyperparameter tuning, keeping the comparison grounded on standard configurations under an equal environment-interaction budget.

| Parameter Category | Parameter | PPO | SAC |
| :--- | :--- | :---: | :---: |
| **Shared** | Policy network | `MlpPolicy` | `MlpPolicy` |
| | Learning rate | `0.0003` | `0.0003` |
| | Discount factor ($\gamma$) | `0.99` | `0.99` |
| **Rollout / Updates** | Batch size | `64` | `256` |
| | `n_steps` / `n_epochs` | `2048` / `10` | — |
| | `train_freq` / `gradient_steps` | — | `1` / `-1` |
| **Algorithm-Specific** | GAE $\lambda$ / Clip range | `0.95` / `0.2` | — |
| | Entropy coefficient | `0.0` | `auto` |
| | Replay buffer / `learning_starts` | — | `1,000,000` / `100` |
| | Target smoothing ($\tau$) | — | `0.005` |

In SAC, `gradient_steps=-1` performs one gradient update per collected environment step. At the end of each run, policies were evaluated deterministically over 100 episodes per seed, and all metrics are reported as $\text{mean} \pm \text{standard deviation}$ across the three seeds.



### 2. Sample Efficiency, Final Performance, and Inter-Seed Consistency

The quantitative summary of the 300,000-timestep runs is reported below:

| Algorithm | Final Evaluation Reward (mean $\pm$ std) | Training Time [s] (mean $\pm$ std) |
| :--- | :---: | :---: |
| **PPO** | $144.67 \pm 28.02$ | $287.06 \pm 30.12$ |
| **SAC** | $175.55 \pm 118.34$ | $11{,}051.80 \pm 2{,}072.68$ |




Figure 5: Mean episode reward $\pm$ standard deviation across three seeds as a function of training timesteps.

From the timestep-based learning curves, both algorithms start in the negative-reward regime (roughly $-175$ for PPO and $-150$ for SAC) and steadily improve over the interaction budget. **SAC displays stronger sample efficiency throughout training**: it crosses zero reward around 45,000–50,000 timesteps, surpasses 100 around 100,000 timesteps, and reaches the 170–185 range near 175,000–200,000 timesteps before fluctuating between roughly 155 and 180 until the end of training. **PPO progresses more gradually**, experiencing a brief dip near 50,000 timesteps before crossing zero around 70,000 timesteps and climbing steadily toward 105–125 during the last third of training.

In final deterministic evaluation, **SAC achieves the higher mean return ($175.55$)**, outperforming **PPO ($144.67$)** by $30.88$ points. Notably, PPO's deterministic evaluation reward ($144.67$) is visibly higher than its late-training average ($\approx 105$), indicating that removing stochastic exploration noise at test time significantly benefits the learned policy.

A decisive finding of this experiment is the **sharp contrast in stability across seeds**:

* **PPO exhibits high consistency:** Its shaded standard-deviation band remains narrow across the entire 300,000-timestep trajectory, culminating in a modest final evaluation standard deviation of $28.02$ (less than $20\%$ of its mean). This stability aligns well with PPO's clipped surrogate objective, which constrains policy updates and limits drastic divergence between runs.
* **SAC suffers from severe inter-seed variance:** Although SAC attains the highest average return, its shaded band widens dramatically beyond 100,000 timesteps—spanning roughly from $30$ to over $300$—and its final evaluation standard deviation reaches $118.34$, more than $4.2\times$ larger than PPO's. Such dispersion indicates that while at least one SAC seed effectively solved the landing task with very high returns, another seed converged to a markedly suboptimal policy. Off-policy actor-critic updates combined with automatic entropy tuning and replay-buffer bootstrapping can amplify sensitivity to early exploration trajectories, leading to polarized outcomes across seeds when hyperparameters are left untuned.

Because only three seeds were evaluated, these standard deviations represent empirical variability rather than formal statistical significance; nonetheless, the gap in dispersion clearly shows that SAC's advantage in mean return comes with substantially higher risk of poor individual runs.



### 3. Wall-Clock Efficiency and the Time–Reward Trade-Off



Figure 6: Mean episode reward $\pm$ standard deviation across three seeds as a function of elapsed training time.

Evaluating learning progress as a function of elapsed wall-clock time reveals an extreme computational disparity between the two methods. PPO completes the full 300,000-timestep training run in an average of **$287.06 \pm 30.12\text{ s}$** (under 5 minutes), appearing as a nearly vertical ascent at the far left of the time axis. By contrast, SAC requires **$11{,}051.80 \pm 2{,}072.68\text{ s}$** (more than 3 hours), making it approximately **$38.5\times$ slower** than PPO. In the aggregated time plot, SAC's curve extends up to roughly $8{,}150\text{ s}$, reflecting the common time horizon bounded by the fastest-completing seed, while total runtime also displays large variability across runs.

This computational gap stems directly from algorithmic structure:

* **SAC** executes dense off-policy updates (`gradient_steps=-1` with batch size `256`), repeatedly sampling from the replay buffer and performing backpropagation across actor, twin critic, target critic, and entropy-temperature networks at virtually every environment step.
* **PPO** collects long 2,048-step rollouts before running a limited number of mini-batch gradient passes (`10` epochs with batch size `64`), keeping wall-clock overhead very low.

From a practical standpoint, the time-based curve highlights a stark trade-off: by the time PPO finishes training completely and delivers a reliable policy ($144.67 \pm 28.02$), SAC is still early in its learning phase and does not reliably match PPO's final performance level until several thousand seconds of wall-clock time have elapsed. Thus, SAC is more **sample-efficient**, whereas PPO is dramatically more **compute- and time-efficient**.


### 4. Cross-Environment Synthesis: `ContinuousCartPole-v0` vs. `LunarLander-v3`

Comparing Task 1 (`ContinuousCartPole-v0`) and Task 3 (`LunarLander-v3`) clarifies how environment difficulty and interaction budgets reshape the relative strengths of PPO and SAC:

| Metric | Task 1 — `ContinuousCartPole-v0` | Task 3 — `LunarLander-v3` |
| :--- | :---: | :---: |
| Training timesteps | $25{,}000$ | $300{,}000$ |
| PPO final reward (mean $\pm$ std) | $500.00 \pm 0.00$ | $144.67 \pm 28.02$ |
| SAC final reward (mean $\pm$ std) | $273.23 \pm 79.52$ | $175.55 \pm 118.34$ |
| PPO training time [s] | $20.23 \pm 0.98$ | $287.06 \pm 30.12$ |
| SAC training time [s] | $404.74 \pm 55.04$ | $11{,}051.80 \pm 2{,}072.68$ |
| Runtime ratio (SAC / PPO) | $\approx 20.0\times$ | $\approx 38.5\times$ |
| Higher mean final reward | **PPO** | **SAC** |
| Lower variance (more consistent) | **PPO** | **PPO** |
| Faster training (wall-clock) | **PPO** | **PPO** |

Because `ContinuousCartPole-v0` and `LunarLander-v3` use entirely different reward scales and termination rules, raw returns cannot be compared directly across environments; only within-environment rankings and relative trends are meaningful. Three overarching patterns stand out:

1. **Reversal in mean-reward ranking:** On the simpler `ContinuousCartPole-v0` benchmark, PPO achieved the theoretical maximum ($500.00$) on every seed and clearly beat SAC ($273.23$). On the more complex `LunarLander-v3` task, the ranking flips in mean terms: SAC reaches a higher average return ($175.55$ vs. $144.67$). Reusing historical transitions via the replay buffer and maintaining entropy-regularized exploration give SAC a stronger sample-efficiency edge when coordinating two thrusters over longer horizons.
2. **Preserved superiority of PPO in consistency:** Unlike mean reward, the stability ranking does *not* reverse. PPO remains markedly more reliable across seeds in both environments ($\pm 0.00$ vs. $\pm 79.52$ on CartPole; $\pm 28.02$ vs. $\pm 118.34$ on LunarLander). On `LunarLander-v3`, SAC's wider variance means that its mean advantage of $30.88$ points is well within one standard deviation of SAC's own spread.
3. **Widening computational gap:** Scaling up from 25,000 to 300,000 timesteps nearly doubles the wall-clock slowdown factor of SAC relative to PPO, growing from roughly $20.0\times$ on CartPole to $38.5\times$ on LunarLander.

Taken together, these experiments confirm that neither algorithm dominates universally under default settings. SAC offers superior sample efficiency and higher peak potential on complex continuous-control tasks, making it attractive when real-world or simulator environment interactions are the primary bottleneck—provided sufficient compute time and tuning are available to curb its seed sensitivity. PPO, conversely, delivers vastly faster wall-clock training and far more predictable cross-seed performance, reaching competitive returns on `LunarLander-v3` in less than five minutes. Because neither algorithm shows fully stabilized convergence at 300,000 timesteps, extending the training horizon or tuning key hyperparameters (such as learning rate, rollout length, or update-to-data ratio) could further shift this balance.
