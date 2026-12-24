# Build your own model with SwiftPy

This tutorial takes you from a new SwiftPy installation to training and using two different models:

1. A custom neural network built using SwiftPy's Tensor, Module and autograd API.
2. A tokenizer-free Swift Channel language model, trained from randomly initialized weights on your own text examples.

Both run on your CPU without NumPy. An optional experimental CUDA backend can run these workflows on an explicitly selected NVIDIA GPU; see [CUDA setup and hardware validation](CUDA.md). All examples use CPU by default. You will create every example dataset locally. No trained weights or network access are needed after obtaining the repository and its build prerequisites. These examples teach the workflow, not how to create a production chatbot from a few samples.

## 1. Build SwiftPy

Use Linux x86-64 with Python 3.10+, Git and a C11 compiler plus standard C/math libraries. From your terminal:

```bash
git clone https://github.com/virusdeflect21/SwiftPy.git
cd SwiftPy
python3 build.py
```

Run the examples from the repository root. The direct build needs no external Python packages, so `python3 -S` works. If you already have setuptools and wheel installed, you can alternatively install the package into your local environment with `python3 -m pip install --no-build-isolation --no-deps .`. See the [README](../README.md) for build options.

## 2. Create a custom neural network

A model is a function with trainable parameters. In SwiftPy, you can define your own `nn.Module` and compose supported operations inside `forward`. Training follows five steps: compute predictions, calculate loss, clear old gradients, backpropagate and update parameters.

We'll learn XOR. It has two input features and two output classes. A linear function alone cannot represent XOR; a nonlinear hidden layer allows the model to learn the relationship.

Create `train_xor.py` in the repository root with the following code:

```python
import json
import random
from pathlib import Path
from swiftpy import tensor, nn, optim, cross_entropy, no_grad

class MyClassifier(nn.Module):
    def __init__(self, seed=42):
        rng = random.Random(seed)
        self.hidden = nn.Linear(2, 8, rng=rng)
        self.output = nn.Linear(8, 2, rng=rng)

    def forward(self, x):
        return self.output(self.hidden(x).tanh())

# Four examples. The input is a [4, 2] FP32 tensor.
x = tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = [0, 1, 1, 0]

model = MyClassifier()
optimizer = optim.AdamW(model.parameters(), lr=0.05)

for step in range(200):
    optimizer.zero_grad()
    logits = model(x)
    loss = cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    if step in (0, 199):
        print(f"step {step + 1}: loss {loss.item():.6f}")

# Inference without constructing a differentiation graph.
with no_grad():
    predictions = [max(range(2), key=row.__getitem__)
                   for row in model(x).tolist()]
print("predictions:", predictions)
assert predictions == y

# state_dict() returns owned model parameter snapshots.
# Serialize them manually as ordinary JSON lists for this tiny model.
weights = {name: value.tolist()
           for name, value in model.state_dict().items()}
Path("xor-weights.json").write_text(json.dumps(weights), encoding="utf-8")

restored = MyClassifier(seed=0)
weights = json.loads(Path("xor-weights.json").read_text(encoding="utf-8"))
restored.load_state_dict({name: tensor(value) for name, value in weights.items()})
with no_grad():
    assert restored(x).tolist() == model(x).tolist()
print("restored predictions match exactly")
```

Run it:

```bash
python3 -S train_xor.py
```

The deterministic example learns `[0, 1, 1, 0]` and verifies exact predictions after a weight round trip. You can change the hidden width (8), learning rate or number of steps to experiment.

The JSON file stores model weights only. Generic SwiftPy models support in-memory `state_dict` snapshots but do not provide a built-in disk checkpoint format or optimizer-state serialization. To continue training this restored generic model, construct a new `optim.AdamW(restored.parameters(), lr=...)`; its moments start fresh. The specialized Swift model below has a full model-plus-optimizer checkpoint format.

See [Tensor operations and limitations](../notes/tensor.md). Custom modules must use the supported FP32 CPU operations; arbitrary PyTorch architectures will not run unchanged.

## 3. Choose your Swift Channel model size

Unlike the generic classifier, Swift Channel uses a specialized native byte-language-model architecture. It sees UTF-8 byte values, not tokens from a tokenizer. Use one of the two supported configurations:

| Configuration | Construction | Trainable parameters |
| --- | --- | ---: |
| Swift 99K | `Swift(d=64, h=229, seed=45)` | 99,351 |
| Swift 1M | `Swift(d=240, h=835, seed=45)` | 999,797 |

Both have a learned 16-dimensional key and a 256-byte copying tape. `d` and `h` identify the supported model and hidden widths. This release does not support arbitrary larger Swift geometries. The 99K model is the faster starting point for debugging a training pipeline; the 1M model provides more parameters for an experiment but is not guaranteed to produce better answers. Start from randomly initialized weights; neither configuration is pretrained in this repository.

## 4. Prepare a chat dataset

We'll use a JSON Lines file: one JSON object per line, each containing a user `prompt` and assistant `reply`. The following examples are newly generated toy data, not a real instruction corpus. Create `toy-chat.jsonl`:

```jsonl
{"prompt":"hi","reply":"hello"}
{"prompt":"yo","reply":"hello"}
{"prompt":"hey","reply":"hello"}
{"prompt":"hello","reply":"hello"}
```

Your own corpus should have diverse, useful examples which you are allowed to train on. Keep private messages, credentials and other sensitive data out. Use separate validation/test examples before tuning. Do not copy the training prompts into your test set and then claim that the model generalizes.

SwiftPy accepts raw byte buffers. The chat convention used here is:

```text
U:hi
A:hello
```

The training script encodes the whole string with UTF-8, constructs `x = raw[:-1]` and `y = raw[1:]`, and sets a mask of `0` or `1` for whether each next-byte target is part of the assistant reply. It scores the first reply byte through the terminating newline. The prompt still contributes context but is not itself a training target.

For example, the bytes of `U:hi\nA:hello\n` contain 12 next-byte prediction positions. Six are scored: the five bytes of `hello` and its final newline. Unicode text may use multiple bytes per displayed character; always compute lengths **after** UTF-8 encoding.

## 5. Create your Swift trainer

Save this complete script as `train_swift.py` alongside `build.py`. It reads the JSONL data, pads each minibatch at the **end** of the row, keeps padding unscored, runs native training, and writes a model+optimizer checkpoint. This example accepts single-line prompts/replies and at most 128 bytes per encoded example; these are tutorial limits for a small CPU demonstration, not the entire framework's context limit.

```python
import argparse
import json
import random
from pathlib import Path
from swiftpy import Swift, AdamW

SIZES = {"99k": (64, 229), "1m": (240, 835)}


def load_examples(path):
    examples = []
    with path.open(encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, 1):
            record = json.loads(line)
            prompt, reply = record["prompt"], record["reply"]
            if (not isinstance(prompt, str) or not isinstance(reply, str)
                    or not prompt or not reply
                    or any(c in prompt or c in reply for c in "\r\n")):
                raise ValueError(f"line {line_number}: expected nonempty single-line strings")
            prefix = ("U:" + prompt + "\nA:").encode("utf-8")
            raw = prefix + reply.encode("utf-8") + b"\n"
            if len(raw) > 128:
                raise ValueError(f"line {line_number}: example exceeds tutorial byte limit")
            x, y = raw[:-1], raw[1:]
            mask = bytes(i >= len(prefix) - 1 for i in range(len(x)))
            examples.append((x, y, mask))
    if not examples:
        raise ValueError("empty dataset")
    return examples


def batch(rows):
    # Equal-length [B,T] rows, flattened in row-major order for SwiftPy.
    width = max(len(row[0]) for row in rows)
    return tuple(b"".join(row[j].ljust(width, b"\x00") for row in rows)
                 for j in range(3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=SIZES, default="99k")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.004)
    args = parser.parse_args()
    if not 1 <= args.steps <= 10000 or not 1 <= args.batch_size <= 8:
        parser.error("choose 1..10000 steps and a tutorial batch size of 1..8")
    if args.output.exists() or (args.resume and args.output.resolve() == args.resume.resolve()):
        parser.error("choose a new output checkpoint filename")

    d, h = SIZES[args.size]
    if args.resume:
        model, optimizer = Swift.restore(args.resume, device=args.device)
        if (model.d, model.h) != (d, h) or optimizer is None:
            parser.error("resume requires the matching size with saved optimizer state")
        # Use the restored optimizer settings rather than recreating its moments.
    else:
        model = Swift(d=d, h=h, seed=45, device=args.device)
        optimizer = AdamW(model, lr=args.lr, clip=1.0)

    data = load_examples(args.data)
    # Deterministic tutorial sampling by saved step number. The framework saves
    # optimizer steps; the training script owns this sampler and dataset order.
    start = optimizer.steps
    for step in range(args.steps):
        rng = random.Random(2026 + start + step)
        rows = [data[rng.randrange(len(data))] for _ in range(args.batch_size)]
        x, y, mask = batch(rows)
        loss = model.train_step(x, y, mask, optimizer, batch=len(rows))
        if step in (0, args.steps - 1):
            print(f"step {optimizer.steps}: {loss:.6f} nats per scored byte")
    model.save(args.output, optimizer)
    print(f"saved {model.nparams:,} parameters to {args.output}")


if __name__ == "__main__":
    main()
```

### Train the 99K model

```bash
python3 -S train_swift.py --size 99k --data toy-chat.jsonl --steps 60 --output chat-99k.spw
```

The script reports mean training loss in nats per scored next-byte target. Lower loss on these repeated examples means the model fits the toy data better; it says nothing on its own about reasoning or unseen prompts. The 0.004 learning rate is chosen for a tiny demonstration, not recommended as a universal learning rate for large corpora.

### Train the 1M model

The same script, batching and data format work with the larger supported model. Start small:

```bash
python3 -S train_swift.py --size 1m --data toy-chat.jsonl --steps 60 --output chat-1m.spw
```

For a system where the optional CUDA backend has been built and passed the hardware test suite, add `--device cuda:0` to this script to request GPU training. Choose a separate checkpoint filename. The CLI also accepts `--device cuda:0` for inference. If CUDA is unavailable, SwiftPy raises an error rather than using CPU. CUDA hardware validation remains pending for this release.

More parameters increase compute and memory use. Adjust batch size down if necessary; do not bypass native workspace limits. A serious larger experiment should compare model quality and performance on the same held-out data and training budget, rather than just comparing parameter counts or one toy response.

## 6. Generate text and resume training

Ask each trained model a question from the toy training set:

```bash
python3 -S -m swiftpy chat-99k.spw --ask 'hi'
python3 -S -m swiftpy chat-1m.spw --ask 'hi'
```

The intended learned reply is `hello`. The included toy dataset teaches one narrow response. More diverse training data and independent evaluation are required for a meaningful language model.

Resume from the saved optimizer state for more steps without overwriting the original checkpoint:

```bash
python3 -S train_swift.py --size 99k --data toy-chat.jsonl --resume chat-99k.spw --steps 10 --output chat-99k-resumed.spw
python3 -S -m swiftpy chat-99k-resumed.spw --ask 'hi'
```

The new checkpoint contains the continued weights, AdamW moments and step count. The tutorial's deterministic sampler uses the saved optimizer step along with the same dataset order and batch size; for a real training pipeline, you must track all dataset/shuffle/RNG state needed for reproducible continuation. Use a new output filename on each run.

For direct inference from Python:

```python
from swiftpy import Swift

model, optimizer = Swift.restore("chat-99k-resumed.spw")
print(model.nparams, optimizer.steps)
print(model.chat("hi", limit=32))

# Access the underlying byte stream across multiple calls.
stream = model.stream()
stream.push(b"U:hi\n")
log_probs = stream.push(b"A:")
assert len(log_probs) == 256
```

`model.chat` uses the `U:`/`A:` format and greedy generation; the limit counts **bytes**, not tokenizer tokens or necessarily characters. A stream is invalidated after its model's weights are updated. Read the [checkpoint guide](CHECKPOINTS.md) if you want to import your own compatible prior FP32 NPZ weights without NumPy.

## 7. Evaluate before scaling up

Separate training success from generalization. Create a validation set containing prompts not in training. You can measure masked validation loss without stepping an optimizer. Save a new example as `evaluate_swift.py`:

```python
from pathlib import Path
from swiftpy import Swift
from train_swift import load_examples, batch

Path("toy-validation.jsonl").write_text(
    '{"prompt":"greetings","reply":"hello"}\n', encoding="utf-8")
model, _ = Swift.restore("chat-99k-resumed.spw")
rows = load_examples(Path("toy-validation.jsonl"))
x, y, mask = batch(rows)
loss, _ = model.loss_and_grads(x, y, mask, batch=len(rows))
print("held-out mean loss:", loss)
print("held-out reply:", repr(model.chat("greetings", limit=32)))
```

```bash
python3 -S evaluate_swift.py
```

`loss_and_grads` computes gradients but does not update weights. The evaluation here uses just one unseen toy prompt; its output is illustrative, not a reliable estimate of generalization. For a real project, plan broader train/validation/test splits, a fixed held-out metric, and a final untouched test set. Record parameters, training byte count, data provenance, seed, runtime and peak memory. Compare configurations at equal budgets, and only make quality or speed claims on measured results.

For CPU timing, see the [benchmark method](../BENCHMARKS.md) and optional reproducible benchmark runner. For the exact supported operations and limitations, return to the [README](../README.md).

## 8. Move beyond the in-memory toy dataset

For a corpus that does not fit in RAM or on disk, use the maintained [streaming trainer](STREAMING.md). It accepts public Hugging Face datasets, file shards and Python iterables; you do not need to copy or rewrite the toy trainer above.
