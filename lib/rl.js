/**
 * Reinforcement learning: an agent that is never told the right move.
 * It tries, sees how long it survives, and makes the moves that led to
 * better-than-expected outcomes more likely. (REINFORCE with a learned
 * baseline; Williams, 1992.)
 */
import { Tensor, softmaxRows } from "./tensor.js";
import { MLP } from "./nn.js";
import { Adam } from "./optim.js";
import { CARTPOLE, start, step, observe } from "./cartpole.js";

export class PolicyAgent {
  /**
   * @param {{inputs?: number, actions?: number, hidden?: number, lr?: number, discount?: number, random?: () => number}} [options]
   */
  constructor({ inputs = 4, actions = 2, hidden = 32, lr = 0.01, discount = 0.99, random = Math.random } = {}) {
    this.config = { inputs, actions, hidden, discount };
    this.policy = new MLP([inputs, hidden, actions], { activation: "tanh", random }); // what to do
    this.critic = new MLP([inputs, hidden, 1], { activation: "tanh", random }); // how well things are going
    this.policyOptimizer = new Adam(this.policy.parameters(), { lr });
    this.criticOptimizer = new Adam(this.critic.parameters(), { lr });
  }

  /** The chance of each action in this situation. */
  probabilities(observation) {
    const scores = this.policy.forward(Tensor.from([observation]));
    return softmaxRows(scores.data, 1, scores.cols);
  }

  /** Choose an action: by chance in proportion to the probabilities, or the likeliest one if `greedy`. */
  act(observation, { random = Math.random, greedy = false } = {}) {
    const probs = this.probabilities(observation);
    if (greedy) return probs.indexOf(Math.max(...probs));
    let pick = random(), action = 0;
    while (action < probs.length - 1 && (pick -= probs[action]) > 0) action++;
    return action;
  }

  /**
   * Learn from a batch of finished episodes.
   * @param {{observations: number[][], actions: number[], rewards: number[]}[]} episodes
   * @returns {{policyLoss: number, criticLoss: number}}
   */
  learn(episodes) {
    const observations = [], actions = [], returns = [];
    for (const episode of episodes) {
      // The return at each step: everything earned from then on, with later rewards counting a little less.
      let running = 0;
      const back = new Array(episode.rewards.length);
      for (let t = episode.rewards.length - 1; t >= 0; t--) back[t] = running = episode.rewards[t] + this.config.discount * running;
      observations.push(...episode.observations);
      actions.push(...episode.actions);
      returns.push(...back);
    }
    const n = actions.length;
    const scale = 1 / (1 - this.config.discount); // keeps the critic's targets near the range -1 to 1
    const x = Tensor.from(observations);

    // The critic learns to predict the return. Its prediction is the baseline: "what usually happens from here".
    this.criticOptimizer.zeroGrad();
    const predicted = this.critic.forward(x);
    const criticLoss = predicted.mse(Tensor.from(returns.map((g) => [g / scale])));
    criticLoss.backward();
    this.criticOptimizer.step();

    // The advantage: how much better this turned out than the critic expected.
    const advantage = returns.map((g, i) => g / scale - predicted.data[i]);
    const mean = advantage.reduce((a, b) => a + b, 0) / n;
    const spread = Math.sqrt(advantage.reduce((a, b) => a + (b - mean) ** 2, 0) / n) || 1;
    const weights = new Tensor(n, this.config.actions);
    for (let i = 0; i < n; i++) weights.data[i * this.config.actions + actions[i]] = -(advantage[i] - mean) / spread / n;

    // Make each action taken more likely in proportion to its advantage (less likely if negative).
    this.policyOptimizer.zeroGrad();
    const policyLoss = this.policy.forward(x).softmax().log().mul(weights).sum();
    policyLoss.backward();
    this.policyOptimizer.step();
    return { policyLoss: policyLoss.item(), criticLoss: criticLoss.item() };
  }

  toJSON() {
    return { config: this.config, policy: this.policy.toJSON(), critic: this.critic.toJSON() };
  }
  static fromJSON({ config, policy, critic }) {
    const agent = new PolicyAgent(config);
    agent.policy = MLP.fromJSON(policy);
    agent.critic = MLP.fromJSON(critic);
    agent.policyOptimizer = new Adam(agent.policy.parameters());
    agent.criticOptimizer = new Adam(agent.critic.parameters());
    return agent;
  }
}

/**
 * Play one episode of pole balancing. The reward is 1 for every step survived.
 * @returns {{observations: number[][], actions: number[], rewards: number[], steps: number}}
 */
export function playCartpole(agent, { random = Math.random, greedy = false, params = CARTPOLE } = {}) {
  let state = start(random);
  const observations = [], actions = [], rewards = [];
  for (let t = 0; t < params.maxSteps; t++) {
    const observation = observe(state, params);
    const action = agent.act(observation, { random, greedy });
    const result = step(state, action, params);
    observations.push(observation);
    actions.push(action);
    rewards.push(1);
    state = result.state;
    if (result.done) break;
  }
  return { observations, actions, rewards, steps: actions.length };
}
