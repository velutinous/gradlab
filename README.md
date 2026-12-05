<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:7F5AF0,100:2CB67D&height=180&section=header&text=gradlab&fontSize=52&fontColor=ffffff&fontAlignY=38" alt="gradlab" width="100%" />
</p>

<p align="center">
  <b>A neural network engine written from scratch in plain JavaScript.</b><br>
  Automatic differentiation, layers and optimisers, plus real models trained on it: a handwriting reader that is 99.25% accurate and a small GPT-style language model. Every gradient is verified. Zero dependencies.
</p>

<p align="center">
  <a href="https://github.com/velutinous/gradlab/actions/workflows/test.yml"><img src="https://github.com/velutinous/gradlab/actions/workflows/test.yml/badge.svg" alt="Tests" /></a>
  <img src="https://img.shields.io/badge/dependencies-0-2CB67D" alt="Zero dependencies" />
  <img src="https://img.shields.io/badge/license-MIT-7F5AF0" alt="MIT license" />
</p>

<p align="center">
  <a href="https://velutinous.github.io/gradlab/"><b>See all six demos on one page →</b></a><br>
  <a href="https://velutinous.github.io/gradlab/playground.html"><b>Watch a network train in your browser →</b></a><br>
  <a href="https://velutinous.github.io/gradlab/draw.html"><b>Draw a digit and have an AI read it →</b></a><br>
  <a href="https://velutinous.github.io/gradlab/write.html"><b>Watch a tiny language model write →</b></a><br>
  <a href="https://velutinous.github.io/gradlab/balance.html"><b>Watch an AI learn to balance →</b></a><br>
  <a href="https://velutinous.github.io/gradlab/words.html"><b>See what a machine thinks words mean →</b></a><br>
  <a href="https://velutinous.github.io/gradlab/dream.html"><b>Watch an AI draw its own digits →</b></a>
</p>

<p align="center">
  <a href="https://velutinous.github.io/gradlab/playground.html"><img src="social.png" alt="The gradlab playground: a network that has learned to separate three interleaved spirals, with its loss curve" width="760" /></a>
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

## A handwriting reader, trained on real data

<p align="center">
  <a href="https://velutinous.github.io/gradlab/draw.html"><img src="social-draw.png" alt="The draw page: a hand-drawn 3, the network's answer of 3 at 98% confidence, and the 28 by 28 picture it actually read" width="760" /></a>
</p>

The [draw page](https://velutinous.github.io/gradlab/draw.html) runs a network trained on MNIST: 60,000 handwritten digits, the standard first benchmark in machine learning. Two networks are trained on it, both in this repository with their weights.

| | Plain network | Convolutional network |
|---|---|---|
| Accuracy on 10,000 digits it never trained on | 98.34% | **99.25%** |
| Mistakes out of 10,000 | 166 | **75** |
| Parameters | 109,386 | **27,690** |
| Shape | 784 → 128 → 64 → 10 | two rounds of filters and pooling, then 400 → 64 → 10 |
| Training time, one CPU core | under 5 minutes | under 8 minutes |

The convolutional network makes fewer than half the mistakes with a quarter of the parameters, because its filters are shared across the whole picture: a stroke is recognised wherever it appears. The draw page uses it, and shows where each of its eight first-layer filters fired on your drawing.

```bash
node scripts/train-digits.js data/mnist 12 mlp    # the plain network
node scripts/train-digits.js data/mnist 6 cnn     # the convolutional network
```

The first run downloads MNIST into `data/mnist`.

Two things make it work on your drawing and not only on the benchmark:

- **The drawing is prepared the way the training digits were**: cropped to the ink, scaled so the longer side is 20 pixels, and centred on its centre of mass in a 28 × 28 frame. The page shows you the result.
- **Training nudges every digit by up to 2 pixels** in a random direction each time it is seen, so the network cannot rely on exact position.

The tests re-measure accuracy on 500 held-out digits kept in the repository, check each of the ten digits separately, and push real digits through the full drawing pipeline at different sizes and positions.

It has limits. The training handwriting is American, from the 1990s, so a 7 with a bar or a 1 with a long flag can be misread. The best published results on MNIST are above 99.7%, from much larger networks.

## A language model, from the same engine

`lib/lm.js` is a decoder-only transformer, the design behind GPT, in about 170 lines: token and position embeddings, multi-head causal self-attention, layer normalisation, residual connections and a next-token loss.

```js
import { TinyGPT, CharTokenizer, sampleWindows, Adam } from "gradlab";

const tokenizer = CharTokenizer.fromText(text);
const tokens = tokenizer.encode(text);
const model = new TinyGPT({ vocab: tokenizer.size, context: 48, dim: 64, layers: 2, heads: 4 });
const optimizer = new Adam(model.parameters(), { lr: 0.003 });

for (let step = 0; step < 2500; step++) {
  optimizer.zeroGrad();
  const loss = model.loss(sampleWindows(tokens, 12, 49));   // 12 random stretches of text
  loss.backward();
  optimizer.step();
}

const written = [...model.generate(tokenizer.encode("ROMEO:"), 200)];
console.log(tokenizer.decode(written));
```

The first model was trained exactly this way on 300,000 characters of Shakespeare (public domain, in `data/`). The run is seeded, so you can reproduce it:

```bash
node scripts/train.js        # about 13 minutes on one CPU core
```

| Training step | Loss | Loss on unseen text |
|---|---|---|
| 1 | 4.13 | 4.12 |
| 500 | 2.13 | 2.12 |
| 1,000 | 1.77 | 1.85 |
| 2,500 | 1.56 | 1.57 |

Pure guessing scores about 4.1. "Unseen text" is the last tenth of the file, which the model never trains on. After 13 minutes on one CPU core it writes this:

```
VOLUMNIA:
What: the come, I wither's wounter
Serviors, the Tas saw trever's you have sworth,
To of find Citizen, my know the mon, the was thus forthy.

MENENIUS:
I should wounds not spititier of you?
```

Character names, line breaks, punctuation and many real words, learned from nothing but "guess the next letter". No meaning, which is the honest limit of a model this small.

### Word pieces instead of letters

Large language models do not read letter by letter. They first learn a vocabulary of common chunks of text, a method called byte-pair encoding: start with single characters, glue together the pair that appears most often, and repeat. `BPETokenizer` in `lib/bpe.js` does this from scratch. After 512 rounds on the Shakespeare text it has learned chunks such as `the`, `you`, `shall ` and `GLOUCESTER:`, and the text is 2.2 times shorter in chunks than in letters.

```bash
node scripts/train.js data/shakespeare.txt models/shakespeare-bpe.json 2500 512   # about 10 minutes
```

Loss per chunk and loss per letter are not comparable, so both models are scored the same way: how surprised they are **per character** of the same unseen text (lower is better), and how many of the words they write are real words that appear in the training text.

| Model | Reads | Parameters | Surprise per character, unseen text | Real words written |
|---|---|---|---|---|
| Letters | 48 letters back | 110,654 | 1.61 | 75% |
| 256 word pieces | 32 chunks back (about 60 letters) | 142,654 | 1.55 | 79% |
| 512 word pieces | 32 chunks back (about 70 letters) | 175,678 | **1.54** | **79%** |

All three had the same 2,500 training steps. The word-piece model is better on both measures, by about 5%. That is a real but modest gain, and it is not a like-for-like win for the tokenizer alone: the word-piece models also see further back and have more parameters, because a bigger vocabulary needs a bigger table.

The [writing page](https://velutinous.github.io/gradlab/write.html) runs the 512 word-piece model. It shows each chunk as a box, shaded by how much attention the model paid to it, read straight from the attention weights.

## Learning by trial and error

Everything above learns from examples with the right answer attached. Reinforcement learning has no right answers: the agent acts, sees how things turn out, and adjusts. `lib/cartpole.js` is the classic test, a pole hinged on a cart, with the physics written out as pure functions. `lib/rl.js` is the agent: a policy network that chooses "push left" or "push right", a critic network that predicts how well things are going, and the REINFORCE rule that makes moves which turned out better than the critic expected more likely.

```js
import { PolicyAgent, playCartpole } from "./lib/index.js";

const agent = new PolicyAgent();
for (let batch = 0; batch < 40; batch++) {
  const attempts = Array.from({ length: 8 }, () => playCartpole(agent));   // try, and fall over
  agent.learn(attempts);                                                    // do more of what worked
}
playCartpole(agent, { greedy: true }).steps;   // 500: the full ten seconds
```

An untrained agent drops the pole in about half a second. Across 30 different random starting points, every one learned to hold it for the full ten seconds, after between 88 and 432 practice attempts (about 200 is typical), which takes one to three seconds of computing. That is fast enough that the [balancing page](https://velutinous.github.io/gradlab/balance.html) does not load a trained model at all: it learns from scratch in front of you, slowed down so you can watch, and then lets you knock the pole to see it recover.

The honest limits: this is a small, well-understood problem, with four numbers in and two choices out. An agent that has only just learned can still be knocked over, and one in ten drifts off the end of the track if left running for a minute.

## A model that draws

Reading a digit means going from a picture to an answer. `lib/vae.js` goes the other way: it is a variational autoencoder, a small ancestor of today's image generators. One half squeezes each picture down to a point on a map of just two numbers. The other half turns any point on that map back into a picture. Training them together arranges the map so that similar shapes are neighbours and the space between them is filled with plausible in-between shapes.

```bash
node scripts/train-dream.js data/mnist 12     # about 17 minutes on one CPU core
```

Nobody tells it which digit is which, yet real 0s, 1s and 7s each land in their own region, and 4s sit next to 9s because they look alike. On the [drawing page](https://velutinous.github.io/gradlab/dream.html) you drag across the map and watch a 3 melt into an 8.

| Pass over the 60,000 digits | Error redrawing digits it never saw |
|---|---|
| 1 | 167.2 |
| 4 | 155.7 |
| 12 | 150.7 |

The drawings are soft at the edges, and that is an honest limit of the design: two numbers are not enough to hold every detail of handwriting. More numbers give sharper drawings and a map that can no longer be shown on a page. Only the half that draws is shipped to the browser, stored as 16-bit numbers (347 KB).

## What words mean, learned from nothing

`lib/words.js` learns a vector (a list of numbers) for every word, using the method known as word2vec. The model is never told what a word means. It is shown pairs of words and asked one question: did these two really appear near each other in the text, or is this a random pairing? Getting good at that pushes words that keep the same company close together.

```bash
node scripts/train-words.js     # about a minute; downloads the full 1.1 MB "tiny Shakespeare" text, which is public domain
```

After reading 203,836 words it knows 3,322 of them (those used at least five times). These are picked from each word's eight nearest neighbours. The rest of the eight are noise, such as the numerals in "Henry VI":

| Word | Its nearest neighbours |
|---|---|
| romeo | juliet, mercutio, tybalt, benvolio, capulet |
| king | richard, edward, henry |
| father | son, grandfather, prince, brother |
| night | day, light, time |
| thou | art, dost, hast, wilt, thy |
| death | die, life, mortal |

It put the cast of one play together, found that kings are called Richard, Edward and Henry, and worked out which verbs go with "thou". It also produces plenty of neighbours that are accidents of a small text ("sword" sits next to "swallow"). Two hundred thousand words is tiny for this method, which is normally fed billions. The [word explorer](https://velutinous.github.io/gradlab/words.html) lets you type any word and see its neighbourhood as a map.

The saved vectors are stored as one byte per number, which makes the file 242 KB and changes no similarity by more than about 0.01.

## What is inside

| File | What it does |
|---|---|
| `lib/tensor.js` | The engine. Matrices that remember how they were computed, and `backward()` to send gradients back through the calculation. Operations: add, subtract, multiply, matrix multiply, transpose, row lookup, 2D convolution, max pooling, ReLU, tanh, sigmoid, exp, log, power, sum, mean, softmax with an optional causal mask, layer normalisation, mean squared error, and softmax cross-entropy. |
| `lib/nn.js` | `Linear` layers and the `MLP` model, with He and Xavier starting weights. |
| `lib/optim.js` | `SGD` with momentum and weight decay, and `Adam`. |
| `lib/data.js` | Four small datasets (spirals, circles, moons, XOR) and a seeded random generator, so every run can be repeated exactly. |
| `lib/lm.js` | `TinyGPT`, a small transformer language model, and a character tokenizer. |
| `lib/bpe.js` | `BPETokenizer`, byte-pair encoding: learns a vocabulary of word pieces from text. |
| `lib/cartpole.js` | The pole-balancing problem: physics, rules and what the agent sees. |
| `lib/vae.js` | `VAE`, a variational autoencoder: learns a 2D map of pictures and draws from any point on it. |
| `lib/words.js` | Word vectors (skip-gram with negative sampling), nearest-word search, and a 2D map by principal components. |
| `lib/rl.js` | `PolicyAgent`, which learns by trial and error (REINFORCE with a learned baseline). |
| `lib/cnn.js` | `ConvNet`, a small convolutional network for 28 × 28 pictures. |
| `lib/digits.js` | Reads the MNIST file format and prepares a drawing for the network. |
| `lib/gradcheck.js` | The gradient checker used to verify the engine. |
| `scripts/train.js`, `scripts/train-digits.js` | Train the two models and save them to `models/`. |
| `index.html` | The front page that presents the demos. |
| `playground.html`, `draw.html`, `write.html`, `balance.html`, `words.html`, `dream.html` | The six live demos. |

## How do you know the maths is right?

A bug in a gradient does not crash. The network just learns a bit worse, and nobody notices. So the engine is tested the way serious numerical code is tested:

- **Every operation is gradient-checked.** The tests nudge each input by a millionth, measure how the result really changes, and require the engine's answer to match to six decimal places. That covers each operation alone, a whole two-layer network, a whole convolutional network, and the entire transformer end to end.
- **The checker is tested too.** One test plants a derivative that is 1% wrong and confirms it gets caught.
- **Training outcomes are asserted, not eyeballed.** With fixed seeds, the tests require a network to reach over 95% on three spirals, over 98% on XOR, and to fit a sine curve. They also require a network with no hidden layer to fail at XOR, because it should.
- **The update rules are checked against hand-worked numbers**, for SGD with momentum, weight decay and Adam's first step.
- **The language model is tested for the property that matters most:** it cannot see the future. Changing later text must leave earlier predictions exactly the same. It must also memorise a sentence and write it back letter for letter.
- **Numerical edge cases are covered.** Scores of plus and minus 1000 give finite losses and gradients, and a calculation 50,000 steps deep does not overflow the stack.

```bash
node --test    # 98 tests, about fifteen seconds
```

## Design notes

- **Tensors are matrices, not single numbers.** A whole batch moves through each layer in one matrix multiplication, stored in a flat `Float64Array`. This is what makes it fast enough to animate in a browser.
- **Softmax and cross-entropy are one operation.** Done separately they overflow on confident predictions. Combined, the gradient is simply the predicted probabilities minus the truth.
- **`backward()` uses an explicit stack**, so depth is limited by memory and not by the JavaScript call stack.
- **Randomness is injected.** Anything random takes a `random` function, so tests and demos can be exactly reproducible.

## What it is not

- It runs on the CPU, in double precision. There is no GPU support, so it suits small networks and datasets. MNIST is about as large as is comfortable.
- Tensors are two-dimensional: images are stored flattened, and the language model handles one stretch of text at a time. There are no recurrent layers.
- The language model is tiny: under two hundred thousand parameters. It learns spelling and the shape of a script, and writes convincing nonsense. It does not understand anything.
- The playground reports accuracy on a held-back quarter of a small synthetic dataset. That demonstrates the idea of generalisation, not a rigorous evaluation.

## License

MIT
