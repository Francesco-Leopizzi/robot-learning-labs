# Experimental analysis

Selected response cells from the original laboratory notebook; assignment prompts and embedded images omitted. Results have not been independently reproduced. Figure numbers may refer to the original notebook.

Inspecting `PointMaze_Open-v3` right after a simulator reset yields both a visual rendering of the arena and the underlying state parameters.



*Fig. 1: Single RGB frame captured immediately after resetting the environment.*

**Environment Inspection Summary**
* **Proprioceptive state $(x, y, v_x, v_y)$:** `[1.758, 0.157, 0.000, 0.000]`
* **Desired goal position:** `[-0.115, -1.230]`
* **Action space:** `Box(-1.0, 1.0, (2,), float32)`
* **RGB observation:** shape `(64, 64, 3)`, dtype `uint8`

**Partial Observability and Control Implications**
Relying on a single static image turns the task into a partially observable problem. A single RGB frame clearly encodes spatial geometry—the agent's coordinates $(x, y)$ correspond to the green ball and the target position to the red marker—but it contains no information about instantaneous velocity $(v_x, v_y)$.

Because the control inputs act as forces rather than direct position updates, lacking velocity makes action selection ambiguous:
* **Different states, identical visuals:** Two situations with the same pixel layout can correspond to very different momentum states.
* **Acceleration vs. braking:** An agent at rest must apply force toward the goal to start moving, whereas an agent already traveling fast toward the target needs to apply a counteracting braking force to avoid overshooting.

As a result, an image-only policy receiving single frames is at a clear disadvantage compared to one with proprioceptive input, especially when it must decelerate and settle precisely on the target.

---

A scripted proportional-derivative (PD) controller configured with gains $K_p = 5.0$ and $K_d = 1.0$ was run for 100 evaluation episodes to collect expert trajectories. The controller succeeded on every attempt, yielding a single demonstration archive of 100 episodes (4,480 observation-action pairs) that will serve as the shared source for the 20-, 50-, and 100-demonstration training splits.



*Fig. 2: Steps needed by the scripted PD teacher to reach the target across all 100 rollouts; the dashed line marks the average episode duration.*

**Rollout and Dataset Metrics**
* **Task reliability:** 100/100 successful rollouts (0 failures, 100% success rate).
* **Episode duration:** 44.8 steps on average (~45 steps), spanning from a shortest rollout of 13 steps to a longest of 85 steps.
* **Final proximity:** Mean final distance to the goal of 0.436.
* **Recorded dataset:** 100 collected demonstrations comprising 4,480 total samples.

**Teacher Optimality and Implications for Behavioral Cloning**
Reaching a 100% success rate guarantees reliable completion, but it does not imply that the PD controller is optimal in trajectory length, execution time, or control efficiency.

This distinction directly affects any Behavioral Cloning (BC) policy trained on these demonstrations:
* **Inherited suboptimality:** Since BC trains the policy to match the demonstrator's actions rather than directly optimizing the underlying task objective, any inefficiencies in the teacher's trajectories are carried over to the learned policy.
* **Closed-loop degradation:** Small action-prediction errors can compound sequentially during closed-loop execution, causing the BC agent to drift and potentially achieve worse performance than the scripted teacher itself.

---

To establish a pure reinforcement learning benchmark for later comparison with the behavioral cloning policies, a pretrained PPO agent was rolled out for 100 evaluation episodes. The policy relies exclusively on visual RGB inputs—with no proprioceptive state or expert demonstrations—and was trained under a sparse goal-reaching reward.



*Fig. 3: Comparison of final and minimum goal distances over 100 evaluation rollouts; the green dashed line marks the 0.45 success threshold.*

**Evaluation Summary (100 Episodes)**
* **Task completion:** 10 successful vs. 90 failed episodes (10% success rate, mean return of 0.100).
* **Episode horizon:** Every unsuccessful rollout timed out at the 150-step limit.
* **Distance metrics:** Average final distance of 2.877, compared to a lower average minimum distance of 1.867.

**Behavioral Observations and Potential Bottlenecks**
The clear gap between the mean minimum distance (1.867) and the mean final distance (2.877) shows that the agent occasionally gets closer to the target during a rollout, only to drift away again before finishing the episode.

Two plausible factors behind this poor performance are the **lack of explicit velocity observations** and the **sparse reward signal** used during training. Isolating how much each factor individually degrades performance, however, requires further controlled comparisons. These evaluation numbers now serve as the visual RL baseline for benchmarking the upcoming behavioral cloning models.

---

## Task 4 – Visual Behavioral Cloning

### Model Architecture and Experimental Protocol

The visuomotor network and the behavioral cloning (BC) training pipeline were implemented in `policy.py` and `train_bc.py`, respectively.

* **Network design:** Three convolutional layers extract visual features passed through a spatial readout layer; when enabled, normalized proprioceptive inputs are concatenated before a two-layer MLP (256 units per hidden layer), followed by a `Tanh` output layer that bounds actions to the environment's valid range.
* **Training configuration:** Each policy was trained for 30 epochs with the Adam optimizer minimizing Mean Squared Error (MSE) on single RGB frames, without applying data augmentation.
* **Controlled ablation (5 runs):** Starting from the scripted teacher dataset, one variable was modified at a time:
  * *Proprioceptive input:* included vs. omitted.
  * *Visual readout:* spatial softmax vs. average pooling.
  * *Dataset size:* 20, 50, or 100 episodes (with the 20- and 50-episode sets taken as prefixes of the full 100-demonstration archive).
* **Closed-loop evaluation:** All five models were tested over 100 rollouts using identical evaluation seeds (`1000`–`1099`), strictly disjoint from the demonstration collection seeds.

### Training Dynamics and Closed-Loop Performance



*Fig. 4: Logarithmic-scale evolution of training and holdout action MSE over 30 epochs across all five BC variants.*

| Visual Readout | Proprioception | Demos | Holdout MSE | Success Rate | Mean Final Distance |
|---|---|---:|---:|---:|---:|
| Spatial softmax | Yes | 100 | 0.012689 | 100% | 0.436852 |
| Spatial softmax | Yes | 50 | 0.106261 | 96% | 0.439303 |
| Spatial softmax | Yes | 20 | 0.084506 | 25% | 1.539680 |
| Average pooling | Yes | 100 | 0.099539 | 68% | 0.764646 |
| Spatial softmax | No | 100 | 0.224639 | 65% | 0.735547 |

### Key Preliminary Takeaways

* **Best overall configuration:** Combining spatial softmax, proprioception, and all 100 demonstrations yields the strongest performance across every metric, reaching a final training MSE of `0.002155`, a holdout MSE of `0.012689`, and a `100%` closed-loop success rate.
* **Impact of missing proprioception:** Removing proprioceptive state produces the worst training and holdout action errors (`0.224639` holdout MSE), indicating that replicating the teacher's control law becomes substantially harder from images alone.
* **Mismatch between offline error and online success:** Notably, the 50-demonstration policy reaches a `96%` success rate despite exhibiting a higher holdout MSE (`0.106261`) than the 20-demonstration policy (`0.084506`, which succeeds only `25%` of the time).

Overall, these initial results show that offline action-prediction accuracy alone does not reliably capture closed-loop control quality—a gap explored more thoroughly in the following questions.

---

**Offline Imitation Fidelity vs. Closed-Loop Control**
Held-out action MSE and closed-loop success capture fundamentally different properties: the former evaluates single-step action accuracy on unseen offline demonstration samples, whereas the latter tests whether the policy can actually guide the agent to the target during live interaction with the environment.

This gap is clearly illustrated by comparing the 100-demonstration spatial-softmax policies with and without proprioception. Dropping proprioceptive input causes holdout MSE to jump from `0.012689` to `0.224639`, which translates online into a drop in success rate from `100%` to `65%` and an increase in mean final distance from `0.436852` to `0.735547`.



*Fig. 5: Final and minimum distances to the target over 100 evaluation rollouts for the image-only spatial-softmax policy; the dashed line marks the 0.45 success radius.*

**What Goes Wrong During Rollouts (Failure Log Breakdown)**
Isolating the `35` unsuccessful episodes out of `100` reveals how the image-only policy fails online:
* **Never entering the target zone:** Out of all `35` failed rollouts, `0` ever crossed inside the `0.45` goal radius (the closest approach across all failures was `0.479116`). The policy is therefore not reaching the target and bouncing back out—it fails to enter the success region in the first place.
* **Approaching and drifting away:** Across failed episodes, the average minimum distance is `0.727442`, while the average final distance climbs to `1.300278`.
* **Concrete rollout example:** In episode `31` (0-indexed), the agent came close to succeeding with a minimum distance of `0.479116`—just outside the `0.45` threshold—yet failed to stabilize its motion and ended the rollout much farther away at `1.267328`.

**Root Causes of the Online Failure**
Two coupled mechanisms explain why the policy struggles to complete the approach once deployed:
1. **Unobserved velocity:** A single RGB frame encodes spatial positions but omits explicit velocity cues, making it difficult for the policy to time acceleration, braking, and fine corrective forces near the goal.
2. **Compounding error:** Even modest action-prediction errors accumulate step by step during closed-loop rollouts, gradually pushing the agent into out-of-distribution states not covered by the teacher's demonstrations.

In short, while held-out MSE only quantifies how closely a policy imitates the teacher on fixed samples, closed-loop success also tests whether the policy can handle the dynamic consequences of its own imperfect actions and reliably finish the task.

---

**Spatial Information Lost by Average Pooling**
The two readout layers compress convolutional feature maps in fundamentally different ways:
* **Spatial softmax** explicitly preserves *where* features activate by computing the expected $(x, y)$ coordinates of the activation distribution across each channel.
* **Average pooling** collapses each feature map to a single scalar mean, discarding the explicit spatial layout of those activations.

Because average pooling is spatially invariant, two feature maps carrying identical activation intensities at completely different coordinates can yield the exact same pooled vector, whereas spatial softmax cleanly distinguishes their locations.

In `PointMaze`, this difference is critical. Even when proprioception supplies the agent's own position and velocity, it contains no direct information about the goal's coordinates. To compute the relative vector to the target, the policy must localize the goal directly from the RGB frame.

**Effect on Offline Error and Closed-Loop Success**
Holding both proprioception and dataset size (100 demonstrations) fixed, swapping spatial softmax for average pooling degrades both offline imitation accuracy and online control performance:

| Visual Readout | Holdout MSE | Success Rate | Mean Final Distance | Mean Episode Length | Failed Episodes |
|---|---:|---:|---:|---:|---:|
| Spatial softmax | 0.012689 | 100% | 0.436852 | 46.82 | 0 |
| Average pooling | 0.099539 | 68% | 0.764646 | 85.99 | 32 |



*Fig. 6: Holdout action MSE, closed-loop success rate, and mean final distance across the three policies trained on 100 scripted demonstrations.*

Replacing spatial softmax with average pooling inflates the holdout MSE by roughly `7.8×` (`0.012689` to `0.099539`), and the online impact is equally pronounced:
* **Lower completion rate and slower trajectories:** Success drops by `32` percentage points (from `100%` to `68%`), while average episode length nearly doubles (`46.82` to `85.99` steps) and mean final distance worsens (`0.436852` to `0.764646`).
* **Failure to enter the target region:** None of the `32` unsuccessful rollouts ever crossed inside the goal radius. In episode `56` (0-indexed), for instance, the agent got as close as `0.461278` before drifting away to finish at `2.223378`.

While convolutional layers may still encode some weak, indirect positional cues that survive global averaging, average pooling cannot explicitly track feature coordinates. For a geometry-driven control task like `PointMaze`, spatial softmax provides a much better suited visual bottleneck—driving both tighter offline action predictions and substantially higher closed-loop reliability.

---

**Scaling Behavior and Saturation (20 $\rightarrow$ 50 $\rightarrow$ 100 Demonstrations)**
Scaling up the number of scripted demonstrations yields a strong overall improvement for the proprioception-enabled spatial-softmax policy, though the gains follow a clear diminishing-returns curve.


*Fig. 7: Closed-loop success rate and mean final distance as a function of demonstration count for the spatial-softmax policy with proprioception.*

| Demonstrations | Training MSE | Holdout MSE | Success Rate | Mean Final Distance | Mean Episode Length | Failed Episodes |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.035820 | 0.084506 | 25% | 1.539680 | 130.72 | 75 |
| 50 | 0.004741 | 0.106261 | 96% | 0.439303 | 51.86 | 4 |
| 100 | 0.002155 | 0.012689 | 100% | 0.436852 | 46.82 | 0 |

* **Steep initial jump (20 $\rightarrow$ 50):** Expanding the training set from 20 to 50 episodes drives the bulk of the improvement—success surges by `71` percentage points (`25%` to `96%`), mean final distance drops sharply (`1.539680` to `0.439303`), and trajectories become much shorter (`130.72` down to `51.86` steps).
* **Diminishing returns, not full saturation (50 $\rightarrow$ 100):** Doubling the data again from 50 to 100 episodes adds only `4` percentage points in success (`96%` to `100%`) and barely shifts the mean final distance (`0.439303` to `0.436852`). While the policy is clearly approaching saturation on task completion by 50 demonstrations, it has **not completely saturated** before 100: the full dataset eliminates the remaining `4` failures and further trims mean episode length from `51.86` to `46.82` steps.

**Note on the Holdout MSE Anomaly**
Counterintuitively, the 50-demonstration policy shows a higher holdout MSE (`0.106261`) than the 20-demonstration model (`0.084506`) despite vastly outperforming it online (`96%` vs. `25%`). Two factors account for this: first, the holdout splits are drawn from different dataset sizes and therefore do not evaluate the exact same set of observations; second, individual action errors do not carry equal weight during closed-loop execution. This once again underscores why offline action MSE cannot replace online evaluation.

**Can More Demonstrations Let the Image-Only Policy Catch Up?**
Feeding more demonstrations to the image-only policy would likely bring partial gains by exposing the network to wider state coverage and improving visual feature extraction, thereby lowering statistical learning error.

However, additional data alone **cannot close the fundamental observability gap** established in Task 1. Because a single RGB frame captures spatial coordinates but lacks velocity $(v_x, v_y)$, two distinct physical states with identical agent and goal positions—yet different velocities—produce the exact same visual observation while demanding different control forces. No amount of extra single-frame demonstrations can remove this inherent ambiguity. Matching the proprioceptive policy would require supplying temporal motion cues (for instance, stacking consecutive RGB frames) rather than merely scaling up the dataset.

---

## Task 5: Behavioral Cloning on Human-Recorded Demonstrations

### 1. Data Collection & Dataset Breakdown

To evaluate imitation learning on human-generated trajectories, 100 manual episodes were gathered via the keyboard collection interface in `pointmaze_il.py`. Unlike the scripted data collection pipeline—which filtered out unsuccessful runs—this procedure saved every recorded trajectory regardless of outcome.

Across the full set of **100 episodes** (**5,539 total steps**, averaging **55.39 steps per episode**), **99 reached the goal** while **1 failed**, yielding a **99% overall demonstration success rate**. Three progressively larger training subsets were constructed by taking the first 20, 50, and 100 episodes:

| Dataset Subset | Total Steps | Mean Length (steps) | Success / Failure Split | Demo Success Rate |
|---:|---:|---:|:---:|---:|
| First 20 episodes | 1,224 | 61.20 | 19 / 1 | 95% |
| First 50 episodes | 2,794 | 55.88 | 49 / 1 | 98% |
| Full 100 episodes | 5,539 | 55.39 | 99 / 1 | 99% |

Because the lone unsuccessful episode occurred within the initial 20 trajectories, it is shared across all three training splits. As more demonstrations are included, the success ratio rises while the mean episode length steadily drops (from 61.20 down to 55.39 steps), indicating that trajectories recorded later in the session became progressively shorter and more efficient.



*Figure 8: Overview of the human-recorded dataset, showing the success/failure breakdown, prefix success rates, and step counts across individual episodes.*



### 2. Training Protocol & Experimental Setup

Three behavioral cloning policies were trained on the 20-, 50-, and 100-episode subsets. To allow a direct comparison against the scripted-policy experiments in Task 4, all architectural choices, optimization hyperparameters, and evaluation seeds were kept identical:

| Component | Configuration |
|---|---|
| **Input modality** | RGB frames + proprioception (`frame_stack = 1`) |
| **Visual encoder readout** | Spatial softmax |
| **Optimization** | Adam optimizer, Mean Squared Error (MSE) loss, 30 epochs |
| **Evaluation protocol** | 100 closed-loop episodes using the exact same seeds as Task 4 |



### 3. Closed-Loop Performance & Error Analysis

The quantitative evaluation across the three dataset sizes is summarized below, alongside the training and holdout loss trajectories over 30 epochs.

| Training Demos | Success Rate | Mean Final Distance | Mean Episode Length | Training MSE | Holdout MSE |
|---:|---:|---:|---:|---:|---:|
| 20 | 33% | 1.384502 | 126.91 | 0.139708 | 0.202691 |
| 50 | 57% | 1.085988 | 106.47 | 0.120579 | 0.466691 |
| 100 | 80% | 0.708363 | 84.54 | 0.116830 | 0.240145 |



*Figure 9: Log-scale training and holdout action MSE over 30 epochs for policies trained on 20, 50, and 100 keyboard demonstrations.*

Three main patterns emerge from these experiments:

* **Consistent gains from dataset scaling:** Expanding the training set drives clear improvements in closed-loop execution. Success rates climb from **33%** (20 demos) to **57%** (50 demos) and reach **80%** (100 demos), accompanied by steady reductions in mean final distance, mean minimum distance, and mean episode length.
* **Disconnect between offline MSE and closed-loop control:** While final training MSE decreases monotonically with dataset size, holdout MSE behaves non-monotonically. Notably, the 50-demo policy exhibits the highest holdout MSE (`0.466691`) yet clearly outperforms the 20-demo policy during rollouts. Similarly, the 100-demo policy delivers the strongest closed-loop performance (80% success) despite maintaining a higher holdout MSE (`0.240145`) than the 20-demo baseline (`0.202691`). Lower offline action-prediction error therefore does not directly predict superior control in closed-loop evaluation.
* **Gap between demonstrator and policy performance:** Even though 99% of the human trajectories successfully reached the target, the best-performing behavioral cloning model caps at an 80% success rate—confirming that near-perfect demonstration success does not automatically guarantee matching policy execution.

---

Because both policy families share the exact same setup—spatial-softmax readout with proprioception, identical training epochs, matching dataset sizes (20, 50, and 100 episodes), and the same 100 evaluation seeds—any performance gap can be isolated to the **demonstration source** (scripted teacher vs. human keyboard control).


##### 1. Closed-Loop Scaling: Scripted vs. Keyboard Policies

Grouping the evaluation metrics by demonstration source highlights two very different scaling regimes as the dataset expands:

| Demos | Scripted Success | Scripted Mean Final Dist. | Keyboard Success | Keyboard Mean Final Dist. |
|---:|---:|---:|---:|---:|
| 20 | 25% | 1.539680 | 33% | 1.384502 |
| 50 | 96% | 0.439303 | 57% | 1.085988 |
| 100 | 100% | 0.436852 | 80% | 0.708363 |



*Figure 10: Mean final distance and mean evaluation episode length for scripted and keyboard policies across 20, 50, and 100 training demonstrations.*

* **Low-data regime (20 demos):** Keyboard demonstrations initially hold an advantage, achieving a higher success rate (**33%** vs. **25%**) and a smaller mean final distance (**1.384502** vs. **1.539680**).
* **Divergent scaling and saturation (20 → 100 demos):** Once more data is added, the scripted policy overtakes the keyboard policy rapidly—jumping from **25%** to **96%** at 50 demos and reaching **100%** at 100 demos (a **+75 percentage-point** total gain, essentially saturating by 50 episodes). By contrast, the keyboard policy climbs steadily from **33%** to **57%** and **80%** (**

---

## Task 6: Comprehensive Benchmark & Success Rate as a Function of Demonstrations

This task aggregates and examines the empirical results across Tasks 3, 4, and 5, evaluating how behavioral cloning (BC) performance scales with dataset size relative to the baseline performance of the demonstration-free, visual Proximal Policy Optimization (PPO) agent.

Evaluating these methods together highlights the interplay between dataset quantity, demonstration source (deterministic algorithmic teacher vs. variable human input), and policy architecture. All reported metrics are based on evaluation trials of 100 closed-loop episodes.



### 1. Scaling Trends: Success Rate vs. Demonstration Count

The relationship between dataset size and closed-loop execution is visualized below, illustrating the growth curves for the BC policy configurations alongside the constant, low-data visual PPO baseline.



*Figure 11: Closed-loop success rates as a function of the number of demonstrations for both scripted and keyboard-driven behavioral cloning models (using spatial-softmax and proprioception), benchmarked against the flat, demo-independent Visual PPO baseline.*

Analyzing these performance curves reveals several critical scaling behaviors:

* **Contrasting Progress Between Data Sources:** While both behavioral cloning approaches benefit significantly from dataset expansion, they follow very different trajectories. At the smallest dataset size (20 demonstrations), the keyboard-trained policy outperforms the scripted policy, securing a **33%** success rate compared to **25%**.
* **The Dominance of Scripted consistency:** As more data becomes available, the deterministic nature of the scripted trajectory source allows the model to gain performance rapidly. Between 20 and 50 demonstrations, the scripted model’s success rate surges from **25%** to **96%**, ultimately capping at a flawless **100%** with 100 demonstrations. By contrast, the keyboard model improves in a more linear, gradual fashion, stepping up to **57%** and then **80%** success.
* **Accelerated Gains vs. Saturation:** The scripted policy reaches near-saturation by 50 demonstrations (showing only a 4 percentage point increase from 50 to 100 demos). The keyboard policy, however, shows a major improvement of **23 percentage points** (from 57% to 80%) when moving from 50 to 100 demonstrations. This indicates that human-driven policies have not yet saturated and may require even larger datasets to fully absorb user-input variability.
* **Overcoming the Reinforcement Learning Baseline:** Since the visual PPO agent relies entirely on environmental rewards without expert guidance, its performance (dashed red line at **10%**) is flat and remains significantly lower than any of the evaluated BC configurations, even when trained on as few as 20 demonstrations.



### 2. Complete Experimental Benchmark Results

The table below compiles all evaluated policies across the study, illustrating the performance trade-offs associated with observations, representation choices, dataset sizes, and demonstration quality.

| Method & Source | Inputs | Visual Pooling | Demos | Holdout MSE | Success Rate | Mean Final Distance |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **PPO** | Image | | | | 10/100 | 2.877000 |
| **BC, scripted** | Image + proprioception | Spatial softmax | 20 | 0.084506 | 25/100 | 1.539680 |
| **BC, scripted** | Image + proprioception | Spatial softmax | 50 | 0.106261 | 96/100 | 0.439303 |
| **BC, scripted** | Image + proprioception | Spatial softmax | 100 | 0.012689 | 100/100 | 0.436852 |
| **BC, scripted** | Image | Spatial softmax | 100 | 0.224639 | 65/100 | 0.735547 |
| **BC, scripted** | Image + proprioception | Average pooling | 100 | 0.099539 | 68/100 | 0.764646 |
| **BC, keyboard** | Image + proprioception | Spatial softmax | 20 | 0.202691 | 33/100 | 1.384502 |
| **BC, keyboard** | Image + proprioception | Spatial softmax | 50 | 0.466691 | 57/100 | 1.085988 |
| **BC, keyboard** | Image + proprioception | Spatial softmax | 100 | 0.240145 | 80/100 | 0.708363 |

*Note: Visual PPO is independent of expert demonstrations, visual pooling layers, and offline holdout MSE, leaving those metrics non-applicable.*



### 3. Takeaways & Key Factors

Reviewing the entire benchmark reveals three fundamental principles for behavioral cloning:

1. **Importance of Dataset Scale & Character:** While increasing the number of demonstrations is universally beneficial, the consistent, rule-based patterns in the expert data appear more critical for reaching high success rates than perfect trial outcomes alone. This is highlighted by the scripted model's rapid approach to 100% success.
2. **The Roles of Information and Feature Preservation:** Feature-rich state representations (proprioception) and spatial-softmax readouts (retaining pixel-level spatial structures) are vital. Removing proprioceptive data or substituting spatial softmax with average pooling drops scripted performance at 100 demos from 100% down to 65% and 68%, respectively, demonstrating the fragility of standard BC architectures without structured sensory/visual pipelines.
3. **The Offline-Online Metrics Disconnect:** Crucially, lower holdout MSE on offline dataset targets does not reliably translate to higher closed-loop test successes. The PPO baseline performs poorest despite lacking these metrics, and the keyboard model's MSE fluctuates without monotonic alignment with actual rollout effectiveness. Therefore, physical interaction remains the only dependable evaluation standard.

---

Across the experimental setup evaluated in this lab, the visual PPO baseline falls far behind every behavioral cloning (BC) configuration, reaching a closed-loop success rate of just **10%** and a mean final distance of **2.877000**.

The table below consolidates the visual PPO baseline against the 100-demonstration BC policies—separating the strictly matched image-only comparison from the proprioceptive configurations:

| Policy (100 Demos for BC) | Observation Space | Success Rate | Gain vs. PPO | Mean Final Distance |
|---|---|---:|---:|---:|
| **Visual PPO (baseline)** | Single RGB image | 10% | — | 2.877000 |
| **BC, scripted (image-only)** | Single RGB image | 65% | +55 pp | 0.735547 |
| **BC, keyboard (proprioceptive)** | RGB + proprioception | 80% | +70 pp | 0.708363 |
| **BC, scripted (proprioceptive)** | RGB + proprioception | 100% | +90 pp | 0.436852 |



##### 1. Matched vs. Asymmetric Comparisons Against Visual PPO

* **Direct comparison under identical observations (Image-only BC vs. Visual PPO):** Comparing PPO against the 100-demonstration image-only scripted BC model provides the cleanest head-to-head test, since neither policy receives proprioception at execution time. Even under this matched constraint, image-only BC beats PPO by **55 percentage points** (**65%** vs. **10%**) and stops much closer to the target (**0.735547** vs. **2.877000**). Both policies suffer from the same observability bottleneck: a single RGB frame shows where the ball and goal are, but omits velocity, complicating acceleration, braking, and trajectory corrections. The large performance gap stems primarily from the **learning signal**. Visual PPO relies on environment interaction with a sparse goal-reaching reward, making exploration and credit assignment difficult when successes occur rarely. Behavioral cloning instead receives dense, step-by-step supervision directly from teacher actions, allowing it to imitate goal-directed trajectories without first discovering them through trial-and-error exploration.
* **Comparison with proprioceptive BC (and the observation-space caveat):** Adding proprioception widens the margin substantially. With 100 demonstrations and spatial softmax, scripted BC achieves **100%** success (**+90 pp** over PPO, final distance **0.436852**) and keyboard BC reaches **80%** (**+70 pp** over PPO, final distance **0.708363**). Because reaching the target requires regulating the agent's physical dynamics rather than merely locating the goal visually, explicit access to ball position and velocity provides a major control advantage. Crucially, however, this comparison is **not strictly equivalent**: proprioceptive BC policies observe state variables unavailable to visual PPO, so the resulting gap reflects both the richer observation space and the difference in learning paradigm.



##### 2. Why Visual PPO Appears as a Horizontal Line in Figure 11

In Figure 11, the horizontal axis tracks the number of expert demonstrations supplied to the behavioral cloning models (20, 50, or 100 episodes), representing their supervised data budget. Because the evaluated visual PPO agent was trained purely through environment rollouts with a sparse reward and never consumed any demonstration dataset, its performance is invariant to the x-axis. Plotting PPO as a flat reference line at **10%** enables direct visual benchmarking at every dataset size, whereas placing it as a single point at a specific x-coordinate would misleadingly tie its performance to a demonstration count.



##### 3. Scope of These Findings

Under the conditions tested here, behavioral cloning clearly outperforms the visual PPO baseline—both when restricted to identical image-only inputs and, even more decisively, when proprioception removes single-frame velocity ambiguity to bring scripted BC to 100% success. Nonetheless, these results do not imply that behavioral cloning is universally superior to PPO. They apply specifically to the evaluated checkpoints, observation spaces, learning signals, and experimental constraints; altering the RL training budget, reward design, or state representation could yield substantially different outcomes.

---

Benchmarking the two 100-demonstration scripted behavioral cloning (BC) models from Task 4 exposes a clear performance deficit when proprioception is removed:

| Policy (100 Scripted Demos) | Success Rate | Holdout MSE | Mean Final Distance | Mean Episode Length |
|---|---:|---:|---:|---:|
| **BC with proprioception** | 100% | 0.012689 | 0.436852 | 46.82 |
| **Image-only BC (1 frame)** | 65% | 0.224639 | 0.735547 | 93.99 |

While the proprioceptive agent solves all 100 evaluation episodes, the single-frame image-only policy fails on **35 episodes**. Notably, none of those 35 unsuccessful rollouts ever enters the goal radius (averaging a minimum distance of **0.727442** and a final distance of **1.300278**), showing that the agent struggles both to get close enough to the target and to sustain reliable goal-directed control.

The root cause is **partial observability**: a single RGB image captures the spatial layout of the ball and target, but omits the ball's velocity. Because the scripted PD teacher computes controls from both position and velocity, nearly identical visual frames can require very different actions depending on current momentum.

**Proposed Modification — Two-Frame Stacking (`frame_stack = 2`):**
To restore missing motion cues without reintroducing proprioception, the input representation is expanded to concatenate two consecutive observations—frame $t-1$ and frame $t$—along the channel axis, increasing the input depth from **3 to 6 channels**. At the start of each episode ($t=0$), the initial frame is duplicated so no visual state leaks across episode boundaries.

Physically, sequential displacement encodes approximate planar velocity:

$$
v_x \approx \frac{x_t - x_{t-1}}{\Delta t}, \qquad v_y \approx \frac{y_t - y_{t-1}}{\Delta t}
$$

Rather than computing these finite differences explicitly, the hypothesis is that the convolutional encoder can infer directional and velocity cues directly from the stacked frames.


### 2. Controlled Experimental Protocol

To isolate the effect of temporal context, every training and evaluation hyperparameter was held strictly identical to the single-frame image-only baseline:

* **Shared settings:** 100 scripted demonstrations, proprioception disabled, spatial-softmax visual readout, 30 training epochs, learning rate `0.001`, batch size `64`, and 100 closed-loop evaluation episodes on the exact same random seeds.
* **Isolated change:** `frame_stack` increased from `1` to `2` (input channels increased from `3` to `6`), which adds parameters only to the first convolutional layer.



### 3. Training Dynamics & Aggregate Performance

Both offline optimization behavior and closed-loop rollout metrics are summarized below across the single-frame and two-frame image-only models:

| Metric | Single-Frame BC (`stack = 1`) | Two-Frame BC (`stack = 2`) | Relative Change |
|---|---:|---:|---:|
| **Final Training MSE** | 0.114109 | 0.079138 | −30.65% |
| **Final Holdout MSE** | 0.224639 | 0.213998 | −4.74% |
| **Closed-Loop Success Rate** | 65/100 (65%) | 66/100 (66%) | +1 pp |
| **Mean Final Distance** | 0.735547 | 0.827086 | +12.45% (worse) |
| **Mean Minimum Distance** | 0.535054 | 0.603374 | +12.77% (worse) |
| **Mean Episode Length** | 93.99 | 93.22 | −0.77 steps |



*Figure 12: Log-scale training and holdout action MSE over 30 epochs for the single-frame and two-frame image-only policies.*



*Figure 13: Aggregate comparison of holdout action MSE, closed-loop success rate, and mean final distance for 1-frame vs. 2-frame inputs.*

Comparing the loss curves with rollout performance yields a **mixed outcome**:

* **Stronger offline fit, modest generalization:** Adding a second frame reduces final training MSE substantially (**−30.65%**), showing a tighter fit to the training trajectories. Holdout MSE also improves, though by a much smaller margin (**−4.74%**).
* **Conflicting closed-loop indicators:** Despite lower offline error and a slight drop in mean episode length (`93.99` to `93.22`), the closed-loop success rate improves by just **1 percentage point** (`65%` to `66%`). Meanwhile, spatial accuracy degrades across the full evaluation set: mean final distance rises by **12.45%** (`0.735547` to `0.827086`) and mean minimum distance climbs from `0.535054` to `0.603374`. Because the core evaluation criteria point in opposite directions, two-frame stacking does not represent a clear net upgrade.



### 4. Seed-Matched Episode Breakdown

Evaluating both models on identical seeds allows direct episode-by-episode pairing, revealing substantial behavioral turnover hidden beneath the nearly identical aggregate success rates:

| | **Single-Frame Succeeded** | **Single-Frame Failed** | **Row Total** |
|---|---:|---:|---:|
| **Two-Frame Succeeded** | 49 | 17 | **66** |
| **Two-Frame Failed** | 16 | 18 | **34** |
| **Column Total** | **65** | **35** | **100** |



*Figure 14: Per-episode final and minimum distances across all 100 evaluation seeds for both policies relative to the goal radius (dashed line).*

* **High outcome turnover with near-zero net gain:** Outcome labels flip on **33 out of 100 episodes**. The two-frame agent recovers **17 episodes** that the single-frame model failed, yet simultaneously fails **16 episodes** that the baseline solved—leaving a net difference of only one episode.
* **Severity of unsuccessful rollouts:** Neither model ever enters the goal radius during failed episodes (`34` failures for two-frame vs. `35` for single-frame). On average, however, the two-frame policy's failed episodes end farther away—mean final distance of **1.596323** vs. **1.300278** and mean minimum distance of **0.938348** vs. **0.727442**. Because the two failure subsets consist of different seeds, this gap does not directly prove worse recovery on the *exact same* difficult states, though it explains why the overall average distance worsened.



### 5. Why Did Two-Frame History Yield Only Marginal Gains?

Supplying consecutive frames makes velocity information theoretically observable, yet four practical bottlenecks can prevent a behavioral cloning policy from capitalizing on it:

* **Data scarcity vs. higher input dimensionality:** Doubling the input channels from 3 to 6 expands the observation space and adds first-layer convolutional weights while keeping the dataset fixed at 100 demonstrations. This limited sample budget may be insufficient to learn robust, generalizable temporal features for closed-loop control.
* **Implicit rather than explicit motion extraction:** Channel-wise concatenation feeds both images into a standard CNN with spatial softmax without explicitly computing frame differences or velocity vectors. Relying solely on indirect action-MSE supervision does not guarantee that the encoder learns accurate dynamical representations.
* **Spatial resolution limits (`64 × 64` pixels):** At low image resolution, frame-to-frame ball displacements—especially at low speeds—can be smaller than the effective granularity of the visual features, blurring velocity cues.
* **Compounding closed-loop errors & statistical noise:** Even when offline holdout MSE drops, minor rollout deviations can steer the agent into out-of-distribution states where errors accumulate rapidly. Moreover, a single-episode gain (`65` vs. `66` successes) falls well within run-to-run variance and cannot establish a reliable improvement without multi-seed training checks.

*(The current measurements are consistent with these mechanisms, though they cannot isolate which factor dominates.)*



### 6. Summary & Future Directions

While replacing a single RGB observation with a two-frame stack slightly lowers holdout MSE (`0.224639 → 0.213998`) and nudges success rate from `65%` to `66%`, it simultaneously worsens mean final distance (`0.735547 → 0.827086`), with newly solved seeds almost completely canceled out by new failures. Providing raw temporal history is therefore not enough on its own: the policy architecture and dataset must also support extracting and exploiting motion cues effectively. Under the tested setup, neither image-only variant clearly dominates the other, and proprioceptive BC remains decisively stronger at **100%** success.

These findings do not rule out visual temporal modeling in general. Follow-up experiments using **explicit spatial-softmax keypoint differences**, **recurrent policies**, or **larger demonstration datasets** would be needed to test whether motion information can be leveraged more reliably without proprioception.
