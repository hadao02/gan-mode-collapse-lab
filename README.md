# GAN mode collapse lab

How do training choices change the diversity a GAN learns? This repository combines a **browser-based diagnostic** with runnable MNIST experiments and measured endpoint data. It is a reconstruction of a research question, not recovered results from the earlier assistantship. Related work: [hadao.dev/projects/](https://hadao.dev/projects/).

```text
Latent vector (+ digit label for cGAN) → Generator → 28×28 image
                                                      ├→ Discriminator ← real images
                                                      └→ Frozen digit classifier
                                                            ├→ confident digit counts
                                                            └→ 64-D features → recall
```

## Explore the interactive lab

```sh
python3 -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000/
npm test
```

No package downloads are needed for the lab; tests use Node 22+. Its deterministic 2D geometry is illustrative, not a trained GAN. Set eight active modes and 90% off-target points: conditional entropy remains one although no target clears the coverage threshold. A point is assigned within 0.35 of a target; coverage requires strictly more than 2% of all points there. Entropy is normalized by ln(8). The trajectory validator accepts exported sample structures; model labels alone do not establish conditional performance.

## MNIST findings

The initial experiment has **27 runs**: three architectures × three recipes × seeds 17, 42, 123. At 1,500 generator updates, mean confidently covered digits (out of 10; each █ ≈ one digit) were:

```text
                     baseline       label smoothing   instance noise
Vanilla              █  0.67        ███ 2.67          █  1.33
cGAN                 █  0.67        █  1.33           █  1.00
DCGAN                   0.00        █  1.00           █  0.67
```

Feature recall was zero at all 432 initial checkpoints. The initial DCGAN discriminator used mixed real/fake inputs for its update but fake-only inputs for the generator update, changing its BatchNorm context. An exploratory **nine-run paired follow-up** matched the mixed context in both updates and reused the frozen evaluator: baseline, smoothing and noise each averaged 9.67 covered digits; feature recall averaged 85.07%, 84.83% and 83.22%, respectively. This is a large observed change in this implementation, not a general causal guarantee. Initial label-smoothed cGAN matched its requested label confidently in only 3.57% of requests on average.

A separate longer-horizon study reported that at 9,000 updates Vanilla reached 8–9 covered digits on average, while dense cGAN remained collapsed in 7 of 9 runs; matched DCGAN showed late-training mode loss. Those longer-run records are not included here. See [protocol, full endpoint table, failures and caveats](research/PROTOCOL.md).

Recalculate the chart and recall from the released **36 individual endpoint records**, without dependencies:

```sh
python3 research/summarize.py
python3 -m unittest discover -s tests -v
```

## Run the MNIST training and evaluation

`research/train_initial.py` is adapted from the archived initial trainer; `research/train_matched.py` is adapted from the follow-up trainer. Both include models, training, a calibrated classifier and feature precision/recall evaluation. Only local data loading and removal of machine-identifying metadata differ from the source. The scripts do not download data. Install Python dependencies `numpy`, `pillow`, and `torch>=2.0` in your own environment; supply the four official MNIST gzip IDX archives in `mnist-cache/` (their standard filenames and checksums are in the code). No dataset, weights, generated images or notebooks are included.

```sh
# Small functional smoke test, not a research result; requires local MNIST.
python3 research/train_matched.py --data mnist-cache --output runs/smoke --device cpu --models dcgan --recipes baseline --seeds 17 --smoke
# One original or matched-context run; use a fresh output directory per configuration.
python3 research/train_initial.py --data mnist-cache --output runs/initial --device cpu --models dcgan --recipes baseline --seeds 17
python3 research/train_matched.py --data mnist-cache --output runs/matched --device cpu --models dcgan --recipes baseline --seeds 17
```

For all 27 initial runs omit filters in train_initial.py. For the nine follow-ups use train_matched.py with only `--models dcgan` as a filter. Default is 1,500 steps and evaluation every 100. Scripts train a new evaluator if none exists in the output directory; the published follow-up instead reused the initial frozen evaluator, which is not distributed here. Consequently these commands are implementations of the protocol, **not exact replays of the reported paired scores**. Outputs include checkpoint metrics, evaluator weights and generated grids; keep them local. Numerical results can vary across devices and software versions.

## Layout

- `src/`, `index.html`, `test/`: existing interactive lab and JS tests.
- `research/`: original-context and matched-context MNIST trainers, summary tool and protocol.
- `data/`: selected per-run endpoint measurements, without raw images or model weights.
- `tests/`: offline integrity and aggregation tests.
