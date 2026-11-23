 
# World-Action Models in Interactive 2D Environments

### Exploring predictive world models, temporal consistency, and action-grounded interaction

<p align="center">
  <em>Can an agent reliably act in a world that it can imagine?</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Research-World--Action%20Models-805ad5" />
  <img src="https://img.shields.io/badge/Environment-2D%20Interactive%20Worlds-orange" />
  <img src="https://img.shields.io/badge/Status-Ongoing%20Research-yellow" />
</p>

---

## About

World-Action Models (WAMs) are an emerging approach to intelligent agents that connects generative world modeling with action generation. Rather than simply responding to observations, a WAM can predict how the world might evolve and use those predictions to inform its actions.

I find this paradigm particularly interesting because it offers an intuitive route toward agents that can anticipate consequences before acting.

However, several questions remain open. Can these models maintain consistent objects and interactions throughout generated sequences? Do their imagined futures accurately reflect the consequences of the agent's actions? And how reliably can an agent use these predictions in an interactive environment?

This research explores these questions through the development and evaluation of WAM-based agents in **interactive 2D environments**.

## Why 2D Environments?

I use 2D environments as a relatively controlled and computationally accessible testbed for studying World-Action Models.

Compared with complex 3D environments, they can offer:

- **Greater experimental control:** Environment dynamics, interactions, and action spaces can be studied in more controlled settings.
- **Lower computational overhead:** Experiments can be conducted without the same computational demands often associated with large-scale 3D environments.
- **Easier analysis:** Object interactions, agent behavior, and temporal inconsistencies can be inspected more directly.

The goal is not simply to transfer existing WAMs into 2D games. It is to use these environments to investigate their capabilities and limitations, and ultimately develop novel WAM-based agents.

## Research Directions

The broader research investigates several aspects of WAM-based interaction:

- **Object persistence and temporal consistency:** Can video-based world models maintain object identity, existence, and coherent interactions across predicted frames?
- **Action-grounded world prediction:** Do generated futures accurately represent the consequences of actions taken by the agent?
- **Interactive and stochastic environments:** How reliable are WAMs when the environment contains unpredictable events and other independently moving entities?
- **WAM-based agent development:** How can these observations inform the design of new agents and planning mechanisms?

These are broader research directions, not claims that every aspect has already been implemented or evaluated.

## Current Research Focus: Selection-Induced Optimism

One of the problems currently under investigation concerns reward-conditioned WAM planning.

When asked to imagine high-return futures, a WAM may generate complete-world trajectories containing unusually favorable stochastic events. These events may contribute to the imagined reward without being caused by the agent's actions.

As a result, selecting actions based only on the desirability of generated futures can favor actions whose apparent success depends on favorable environmental realizations.

**The current research question is:**

*Does selecting desirable reward-conditioned futures lead an agent to overestimate the value of the actions inferred from them?*

### Current Approach

I am investigating a critic-guided candidate selection framework:

```text
Current Observation
        |
        v
Reward-Conditioned Future Generation
        |
        v
Multiple Candidate Futures
        |
        v
Inverse Dynamics
        |
        v
Candidate Action Sequences
        |
        v
Offline Monte Carlo Return Estimator
        |
        v
Value-Based Candidate Selection
        |
        v
Execute First Action and Replan
```

The world model generates candidate futures, and an inverse dynamics model infers the corresponding actions. An offline-trained Monte Carlo return estimator then evaluates the first inferred action of each candidate.

Only the first action of the selected sequence is executed. The agent receives a new observation and repeats the process.

The critic is trained on PPO expert data from Procgen, using approximately one million transitions per game. Its target is the expected return under the dataset's continuation behavior, rather than an assumed optimal action-value function.

### Current Status

This investigation is ongoing. Experiments are being conducted across multiple Procgen environments.

The optimism problem is one current research checkpoint within the broader thesis. Resolving or better understanding it may lead to further investigations into other limitations of WAMs and the development of additional WAM-based agents.

---

## Demonstrations

A look at the model's imagined futures and its behavior in actual interactive environments.

### 1. World-Model Generations

Visual predictions produced by the world model.

<p align="center">
  <a href="assets/demos/world_generation.mp4">
    <img src="assets/demos/world_generation.gif" width="80%" alt="World-model generation demonstration" />
  </a>
</p>

<p align="center">
  <em>Generated future observations.</em>
</p>

[Watch the full video](assets/demos/world_generation.mp4)

### 2. Agent Gameplay

The agent interacting with the actual environment.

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

[Watch the mp4 videos](assets/demos/)

### 3. Additional Demonstrations

Further examples of candidate futures, action selection, and experiments will be added as the research progresses.

---

## Experimental Environment

Current experiments use procedurally generated environments from [Procgen](https://github.com/openai/procgen).

The repository contains the implementation and experimental artifacts associated with this ongoing research. See the project files for the available code, models, and experiment configurations.

## Project Status

<badge>Ongoing research</badge>

This repository documents an evolving research project within my Master's thesis at the Department of Computer Science, Shahid Beheshti University.

The current implementation and experiments focus on reward-conditioned planning and selection-induced optimism. The broader research remains concerned with understanding WAM capabilities and limitations in interactive 2D environments and developing novel WAM-based agents.

Experimental results, additional environments, and new research directions will be documented as the project develops.

---

<p align="center">
  <em>Not just imagining what happens next, but understanding whether an agent can make it happen.</em>
</p>
