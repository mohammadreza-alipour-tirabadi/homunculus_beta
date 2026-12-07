<p align="center">
  <img src="assets/logo/homunculus_logo3_1.png" width="720" alt="Homunculus logo"/>
</p>



<h1 align="center">HOMUNCULUS</h1>

<h3 align="center">
  World-Action Models in Interactive 2D Environments
</h3>

<p align="center">
  <em>Imagining possible worlds. Turning imagination into action.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Research-World--Action%20Models-8B5CF6" />
  <img src="https://img.shields.io/badge/Environment-Interactive%202D-orange" />
  <img src="https://img.shields.io/badge/Status-Ongoing%20Research-yellow" />
</p>

---

## About

World-Action Models (WAMs) offer an intuitive approach to building interactive agents by connecting generative world prediction with action generation. Rather than simply reacting to observations, an agent can imagine possible futures and use them to guide its actions.

The project takes its name from the classical concept of the **homunculus**, a hypothetical miniature human or inner observer. The analogy resonated with the architecture of World-Action Models: a system that imagines possible futures and translates them into actions through a coordinating mechanism. While no literal inner agent exists, the metaphor captures the relationship between imagination and action that motivates this project.

Homunculus is an ongoing research project exploring the capabilities, limitations, and potential of World-Action Models in interactive 2D environments, with the broader goal of investigating and developing novel WAM-based agents.

---

## Homunculus in Action

### Imagining

*What might the world look like moments from now?*

Examples of visual predictions produced by the world model.

<p align="center">
  <a href="assets/demos/world_generation.mp4">
    <img src="assets/demos/bossfight1.gif" width="20%" alt="World-model generation demonstration" />
  </a>
 <a href="assets/demos/world_generation.mp4">
    <img src="assets/demos/bossfight2.gif" width="20%" alt="World-model generation demonstration" />
  </a>
 <a href="assets/demos/world_generation.mp4">
    <img src="assets/demos/bossfight3.gif" width="20%" alt="World-model generation demonstration" />
  </a>
</p>

<p align="center">
  <em>Imagined future frames by world model in procgen's boss fight conditioned on high return.</em>
</p>

[Mp4 versions of the video generations](assets/demos/world_generation.mp4)


### Acting

*Imagined futures are only useful if an agent can act in the world.*

Example of the agent interacting with the actual environment.

<p align="center">
  <a href="assets/demos/samplechaser1.mp4">
    <img src="assets/demos/chaser1.gif" width="20%" alt="Chaser agent gameplay demonstration" />
  </a>
 <a href="assets/demos/samplechaser2.mp4">
    <img src="assets/demos/chaser2.gif" width="20%" alt="Chaser agent gameplay demonstration" />
  </a>
 <a href="assets/demos/samplechaser3.mp4">
    <img src="assets/demos/chaser3.gif" width="20%" alt="Chaser agent gameplay demonstration" />
  </a>
</p>

<p align="center">
  <em>Closed-loop agent-environment interaction in procgen's chaser.</em>
</p>

[Mp4 versions of the game play footage](assets/demos/)


---

## Why 2D Environments?

While World-Action Models offer an interesting paradigm for interactive agents, several fundamental questions remain regarding their reliability and capabilities.

Video-based world models, for example, may struggle with object persistence, temporal consistency, and maintaining coherent interactions across generated frames. Furthermore, studying these systems in complex environments can make experimentation computationally expensive and difficult to control.

I use interactive 2D environments as a more accessible and controlled testbed for studying these limitations.

They provide several advantages:

- **Experimental control:** Dynamics, interactions, and action spaces can be studied under more controlled conditions.
- **Computational accessibility:** Experiments can be conducted with substantially lower computational overhead than many complex 3D setups.
- **Interpretability:** Agent behavior, object interactions, and inconsistencies in generated futures can often be inspected more directly.
- **Rapid experimentation:** New ideas and agent designs can be tested across diverse environments.

The goal is not simply to deploy existing WAMs in 2D games, but to use these environments to better understand their behavior and investigate new agent designs that can be easily transferred to 3D environments. This is a central theme i have kept in mind during my experimentations and design investigations. I have been careful not to take shortcuts available in environments with low dimensional observations and actions.

---

## Research Directions

The broader research explores questions surrounding World-Action Models and their use in interactive environments.

### Temporal Consistency & Object Persistence

Can a world model maintain object identity, existence, spatial consistency, and coherent interactions throughout its imagined future?

### Action Grounding

Do generated futures accurately represent the consequences of the actions inferred from them? How closely does imagined behavior correspond to actual environment dynamics?

### Stochastic Environments

How reliably can WAMs reason and act when the environment contains randomness and events that are not controlled by the agent?

### WAM-Based Agent Development

How can insights into WAM limitations inform the development of novel agents, planning mechanisms, and action-selection strategies?

These are broader research directions. The specific problems being investigated and the methods developed may evolve as the project progresses.

---

## Current Research Focus
### Selection-Induced Optimism in Reward-Conditioned Planning

One of the problems currently under investigation concerns planning with reward-conditioned World-Action Models.

When prompted to imagine desirable futures, a model may generate trajectories containing unusually favorable stochastic events. Such events can contribute to the imagined outcome without necessarily being caused by the agent's actions.

Consequently, selecting actions based on the desirability of their associated generated futures may lead to overly optimistic decisions.

The current investigation studies this potential mismatch between imagined outcomes and the expected consequences of executing their inferred actions.

### Approach

The current framework combines reward-conditioned future generation, inverse dynamics, and offline return estimation to select actions from imagined futures.

All three components—the world model, inverse dynamics (ID) model, and return critic—are trained using the same offline dataset, collected by a PPO agent trained following the method from the paper *The Generalization Gap in Offline RL*. The dataset contains approximately one million transitions per Procgen game.

The planning process operates as follows:

1. **Future generation:** The world model generates multiple candidate future sequences conditioned on the current observation and desired reward.
2. **Action inference:** The inverse dynamics model infers action sequences corresponding to the generated futures.
3. **Candidate evaluation:** The critic estimates the return associated with the first inferred action of each candidate.
4. **Selection:** The candidate with the highest estimated return is selected.
5. **Execution and replanning:** Only the first action is executed. The agent observes the actual environment and repeats the process.

```text
       PPO Policy trained using the method in 
       "The GeneralizationGap in Offline RL"
                       |
        Shared Offline PPO Dataset
                       |
          +------------+------------+
          |            |            |
          v            v            v
     World Model   Inverse ID     Return
       (WM)         Model         Critic
          |            |            |
          +------------+------------+
                       |
             Reward-Conditioned
              Future Generation
                       |
                       v
              Candidate Futures
                       |
                       v
               Inferred Actions
                       |
                       v
             Critic-Based Ranking
                       |
                       v
              Execute First Action
                       |
                       v
               Observe and Replan
```

The critic is trained using Monte Carlo returns from the dataset, estimating the return associated with a visual observation and candidate action under the dataset's continuation behavior, rather than assuming access to an optimal action-value function. Its reliability consequently depends on dataset coverage, partial observability, and generalization to candidate actions proposed by the WAM.


### Current Status

Experiments are currently underway across multiple Procgen environments.

This problem represents one research checkpoint within the broader project. It is not the entirety of the thesis, but an investigation that may inform further study of WAM limitations and the development of additional WAM-based agents.

---

## Experimental Environment

Current experiments use [Procgen](https://github.com/openai/procgen), a benchmark of procedurally generated environments designed for reinforcement learning.

The environments provide a setting for studying agent behavior under varied layouts, dynamics, and stochastic outcomes.

---

## Project Status

<blockquote>
Homunculus is an evolving research project. The implementations, experiments, and research questions are actively being developed.
</blockquote>

Current work includes:

- Investigating WAM capabilities and limitations in interactive 2D environments.
- Studying temporal consistency and action-grounded predictions.
- Exploring reward-conditioned planning and selection-induced optimism.
- Developing and evaluating novel WAM-based agent approaches.
- Running experiments across procedurally generated environments.

Further experiments, demonstrations, and research directions will be added as the project develops.

---

<p align="center">
  <em>Not just imagining what happens next, but understanding whether an agent can make it happen.</em>
</p>
