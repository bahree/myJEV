# A hands-on route through myJEV

Run a request, inspect the response, then follow the arithmetic that produced it. This walkthrough takes the same hands-on approach as [helloLondon](https://github.com/bahree/helloLondon). Here the model chooses an answer from a supplied list, and we also need to check whether its confidence helps us catch mistakes.

## 1. Install once, choose the amount of compute

Start by [scoring one support ticket with the 0.8B CPU Docker command](docker.md#08b-on-cpu). The [seven-request CPU batch](docker.md#cpu-batch) uses the same model. To run the Python exercises below, use Python 3.12 on Linux and the [locked installation](quickstart.md#install-and-test). Reading the reports requires no installation. The arithmetic and calibration labs run on CPU without downloaded model weights. Released Qwen scoring was tested on 24 GB A30 GPUs; its first load downloads a separately pinned backbone. An adapter stores the learned update; inference also needs the pinned backbone.

| Route | First executable step | What you learn |
|---|---|---|
| CPU arithmetic | `.venv/bin/python scripts/training_mechanics_demo.py` | A supervised update, a low-rank update and confidence reward |
| CPU confidence lab | `.venv/bin/python scripts/calibration_lab.py --output results/my-calibration-lab` | Matched losses, held-out calibration and known probabilities |
| Published model | `.venv/bin/python scripts/run_demos.py` | Actual decisions and failure cases with no training |
| Build from scratch | [Build-from-scratch commands](scratch.md) | Byte tokens, encoder features, candidate scoring and failure diagnosis |
| Build a decision head | [Candidate-attention commands](candidate-head.md) | Token spans, masked attention and head-only learning on frozen Qwen |
| Train adapters | [Training commands](training.md#run-it) | Fixed backbone, LoRA parameters and matched continuation branches |
| Run a service | [Inference and Docker](inference.md) | The same decision exposed through Python, CLI and HTTP |

Use a new output folder for the calibration lab. It refuses to overwrite existing evidence. Its [recorded report](../results/calibration-lab-v1/report.md) and [executed source](../results/calibration-lab-v1/executed-script.py) preserve the original experiment.

## 2. Follow one decision

Start with a customer saying, “I was charged twice.” In [the request file](../examples/request.json), `context` contains that text, `instructions` asks for the appropriate support route, and `candidates` supplies billing, technical support and other. Each candidate includes a description of what belongs there. The recorded Linux 0.8B CPU run returned these fields:

```json
{
  "selected_id": "billing",
  "selection_scores": {
    "billing": 0.975704550743103,
    "technical": 0.0201332475990057,
    "other": 0.004162244964390993
  },
  "confidence": 0.975704550743103,
  "confidence_mode": "selection"
}
```

The selection scores across the three choices sum to one. The highest score, about 97.57%, belongs to `billing`. The [complete CPU response](../results/docker-reader-v1/cpu-single-responses.jsonl) identifies the model files and calibration used to compute it. The [separate 4B NVIDIA response](../results/docker-reader-v1/gpu-single-responses.jsonl) also selected `billing`, at about 98.34%.

This release uses the selected option's score as its confidence after **temperature calibration**, an adjustment fitted on separate examples. That is why the two numbers match here. Other releases calculate confidence with a separate learned head. The fields describe different things even when their values happen to be equal.

[Prompt rendering](../src/myjev/prompt.py#L22) associates each candidate description with a short label that occupies one token, called an alias. The prompt contains the aliases and descriptions. The [model](../src/myjev/model.py#L24) runs Qwen once and takes the dot product of its final hidden state with each alias's output vector. These scores are the logits. The [response code](../src/myjev/inference.py#L123) divides the logits by a positive temperature and applies softmax to get probabilities, then maps the highest-scoring alias to the original candidate ID. Positive temperature scaling changes the probabilities and preserves their order. The RL artifact assigns probabilities to 21 possible confidence values for each candidate and reports their probability-weighted average for the selected answer. The [architecture guide](architecture.md#confidence-has-its-own-meaning) works through that calculation.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
flowchart TB
  I[Input tokens]

  subgraph GENERATE["LLM text generation"]
    G[Backbone pass] --> T[Output token]
    T --> R[Append token]
    R -->|Repeat until finished| G
  end

  subgraph SCORE["myJEV decision scoring"]
    D[One Qwen backbone pass] --> S[Candidate scores]
    S --> A[Selected ID and confidence]
  end

  I --> G
  I --> D
```

### Change one fact and inspect the mistake

Use the [CPU refund exercise](docker.md#change-one-fact-in-the-refund-request) to score a day-13 request and then change only its `context` to day 14. The rule allows refunds before day 14, so we expect `approve` and then `deny`. Here are the [saved Linux 0.8B CPU results](../results/docker-reader-v1/cpu-batch-responses.jsonl) for that pair.

| Full days since purchase | Expected | Selected | Confidence | Correctness |
|---|---|---|---:|---:|
| 13 | `approve` | `approve` | 0.988531 | 1 |
| 14 | `deny` | `approve` | 0.988190 | 0 |

Brier loss squares the difference between confidence and correctness. Averaging the two cases gives `((0.988531 - 1)**2 + 0.988190**2) / 2`, about 0.488325. The confident day-14 mistake contributes the larger error. This pair illustrates how the score penalizes a confident mistake. Measuring calibration requires checking many labelled decisions. A different positive temperature can change the reported confidence. The order of the logits stays fixed, so `approve` still has the largest probability.

In the [4B NVIDIA run](../results/docker-reader-v1/gpu-batch-responses.jsonl), the same day-14 input returned `deny`. The [original GPU comparison](../results/demos-v1/report.md#recorded-answers) also records an 0.8B error at confidence 0.9892. Comparing the 0.8B CPU run with the 4B NVIDIA run changes both model size and device. The [seven authored examples](docker.md#cpu-batch) exercise the interface. The [archive evaluation](datasets/blog-archive.md) uses actual blog posts.

Once you have the pair, try [changing the refund rule itself](docker.md#change-the-refund-rule).

See [architecture](architecture.md) for the network computation and [contract tests](../tests/test_contract.py) for the checks on request and response structure.

## 3. Understand what the optimizer changes

With a correct class at index 1 and logits `[0, 0, 0]`, cross-entropy starts at `log(3)`. Its logit gradient is `[1/3, -2/3, 1/3]`. A gradient-descent step of size 0.3 moves the logits to `[-0.1, 0.2, -0.1]`: the correct answer becomes more probable. The arithmetic lab prints the actual values.

LoRA represents a weight update as `B @ A`. With `W` shaped `[d_out, d_in]`, `A` shaped `[r, d_in]` and `B` shaped `[d_out, r]`, the layer computes `W @ x + B @ (A @ x)` apart from the configured scaling. Freezing `W` reduces trainable state, but that multiplication still runs. The [training guide](training.md) explains BF16 versus NF4 and why the three GPUs run independent models.

For correctness `c` and confidence `q`, reward is `c - (q-c)^2`. A correct answer at 0.9 receives 0.99; an incorrect answer at 0.9 receives -0.81. Exact optimization sums reward over every candidate/confidence action. Sampled REINFORCE estimates the same objective using eight samples with a leave-one-out baseline. The frozen supervised reference supplies KL regularization. [Objective tests](../tests/test_objectives.py) check arithmetic and gradients. A proper-scoring reward component does not establish calibration of the full joint objective.

## 4. Decide whether it improved

Use training data for gradients, validation for permitted configuration selection, calibration for temperature or escalation thresholds, and test data once for the frozen comparison. Training loss alone does not establish useful generalization. Seed variation and shared examples matter when comparing methods.

Suppose a fixed threshold accepts 80 of 100 requests and four accepted decisions are wrong. Coverage is 80%, and accepted-case error is 4/80 = 5%. Dividing by all 100 requests would use the wrong denominator. Those counts still need uncertainty and the threshold must have been chosen on calibration data. A perfect reviewer for the other 20 is a simulation unless reviewer performance was measured.

The [decision lessons](decision-lessons.md) work through the error counts, costs and confidence estimates. For the actual runs, use [experiments](experiments.md). ModernBERT and TF-IDF are worth comparing when the labels are fixed, although their interfaces and training budgets differ from myJEV’s request-supplied choices.

## 5. Package what the reader actually needs

Load the manifest-pinned backbone, tokenizer, adapter, confidence head and calibration together. A resumable training state additionally contains optimizer and random-number state; it is not required for inference. The [model cards](../model_cards/README.md) explain each released variant.

```mermaid
flowchart TB
  M["Manifest: revisions<br/>and checksums"] --> L[Shared loader]
  B["Pinned backbone<br/>and tokenizer"] --> L
  A["Adapter and heads<br/>prompt and calibration"] --> L
  L --> P[Python score]
  P --> CLI[CLI]
  P --> HTTP[HTTP and Docker]
```

The published `amitbahree/myjev:0.1.4` image passed direct Hub loading and exact host/container response comparison. [Hosting](hosting.md) separates this measured local path from the unexecuted managed endpoint recipe. The image is separately published on [Docker Hub](https://hub.docker.com/r/amitbahree/myjev), with a [verified digest and run commands](inference.md#gpu-docker). Neither weights nor image publication creates an always-on service.
