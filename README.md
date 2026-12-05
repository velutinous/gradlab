<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:7F5AF0,100:2CB67D&height=180&section=header&text=gradlab&fontSize=52&fontColor=ffffff&fontAlignY=38" alt="gradlab" width="100%" />
</p>

<p align="center">
  <b>A neural network engine written from scratch in plain JavaScript.</b><br>
  Automatic differentiation, layers and optimisers in about 500 readable lines. Every gradient is verified. Zero dependencies.
</p>

<p align="center">
  <a href="https://github.com/velutinous/gradlab/actions/workflows/test.yml"><img src="https://github.com/velutinous/gradlab/actions/workflows/test.yml/badge.svg" alt="Tests" /></a>
  <img src="https://img.shields.io/badge/dependencies-0-2CB67D" alt="Zero dependencies" />
  <img src="https://img.shields.io/badge/license-MIT-7F5AF0" alt="MIT license" />
</p>

<p align="center">
  <a href="https://velutinous.github.io/gradlab/"><b>Watch it train in your browser →</b></a>
</p>

<p align="center">
  <a href="https://velutinous.github.io/gradlab/"><img src="social.png" alt="The gradlab playground: a network that has learned to separate three interleaved spirals, with its loss curve" width="760" /></a>
</p>

---

## What this is

Modern AI is built on one idea: write a calculation, then have the computer work out how to change every number in it to make the answer better. That is automatic differentiation, and frameworks like PyTorch are built around it.

gradlab is that idea, small enough to read in one sitting. It is a working engine: it trains real networks, in Node or in the browser, and the [live playground](https://velutinous.github.io/gradlab/) runs on exactly the code in this repository.

It is for learning, teaching and small experiments. It is not a replacement for a production framework: see [What it is not](#what-it-is-not).

## Use it

```js
import { MLP, Adam, DATASETS, accuracy } from "gradlab";

const data = DATASETS.spirals(300);                 // three interleaved spirals
const model = new MLP([2, 32, 32, 3]);              // 2 inputs, two hidden layers, 3 classes
const optimizer = new Adam(model.parameters(), { lr: 0.02 });

for (let step = 0; step < 600; step++) {
  optimizer.zeroGrad();
  const loss = model.forward(data.x).crossEntropy(data.labels);
  loss.backward();                                  // work out every gradient
  optimizer.step();                                 // nudge every weight
}

console.log(accuracy(model, data.x, data.labels));  // above 0.95
```

Install straight from GitHub:

```bash
npm install github:velutinous/gradlab
```

Or go lower level and differentiate anything:

```js
import { Tensor } from "gradlab";

const x = Tensor.scalar(3);
const y = x.mul(x).add(x);   // y = x² + x
y.backward();
x.grad[0];                   // 7, because dy/dx = 2x + 1
```

## What is inside

| File | What it does |
|---|---|
| `lib/tensor.js` | The engine. Matrices that remember how they were computed, and `backward()` to send gradients back through the calculation. Operations: add, subtract, multiply, matrix multiply, ReLU, tanh, sigmoid, exp, log, power, sum, mean, mean squared error, and softmax cross-entropy. |
| `lib/nn.js` | `Linear` layers and the `MLP` model, with He and Xavier starting weights. |
| `lib/optim.js` | `SGD` with momentum and weight decay, and `Adam`. |
| `lib/data.js` | Four small datasets (spirals, circles, moons, XOR) and a seeded random generator, so every run can be repeated exactly. |
| `lib/gradcheck.js` | The gradient checker used to verify the engine. |
| `index.html` | The playground. |

## How do you know the maths is right?

A bug in a gradient does not crash. The network just learns a bit worse, and nobody notices. So the engine is tested the way serious numerical code is tested:

- **Every operation is gradient-checked.** The tests nudge each input by a millionth, measure how the result really changes, and require the engine's answer to match to six decimal places. That covers each operation alone and a whole two-layer network end to end.
- **The checker is tested too.** One test plants a derivative that is 1% wrong and confirms it gets caught.
- **Training outcomes are asserted, not eyeballed.** With fixed seeds, the tests require a network to reach over 95% on three spirals, over 98% on XOR, and to fit a sine curve. They also require a network with no hidden layer to fail at XOR, because it should.
- **The update rules are checked against hand-worked numbers**, for SGD with momentum, weight decay and Adam's first step.
- **Numerical edge cases are covered.** Scores of plus and minus 1000 give finite losses and gradients, and a calculation 50,000 steps deep does not overflow the stack.

```bash
node --test    # 34 tests, about two seconds
```

## Design notes

- **Tensors are matrices, not single numbers.** A whole batch moves through each layer in one matrix multiplication, stored in a flat `Float64Array`. This is what makes it fast enough to animate in a browser.
- **Softmax and cross-entropy are one operation.** Done separately they overflow on confident predictions. Combined, the gradient is simply the predicted probabilities minus the truth.
- **`backward()` uses an explicit stack**, so depth is limited by memory and not by the JavaScript call stack.
- **Randomness is injected.** Anything random takes a `random` function, so tests and demos can be exactly reproducible.

## What it is not

- It runs on the CPU, in double precision. There is no GPU support, so it suits small networks and datasets.
- Tensors are two-dimensional. There are no convolutions, attention layers or recurrent layers.
- It has dense layers only, and trains on the full dataset each step in the examples.
- The playground reports accuracy on a held-back quarter of a small synthetic dataset. That demonstrates the idea of generalisation, not a rigorous evaluation.

## License

MIT
