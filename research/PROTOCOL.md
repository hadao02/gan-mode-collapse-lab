# Experimental protocol and results

## Design

The initial MNIST study crossed Vanilla GAN, class-conditional GAN and DCGAN with baseline, one-sided label smoothing and instance noise, using seeds 17, 42 and 123 (27 runs). It used 1,500 generator and discriminator updates, batch size 128, latent dimension 64 and Adam at 0.0002 with betas (0.5, 0.999). Training images are sampled with replacement and scaled to [−1, 1]. The objective is discriminator BCE and non-saturating generator BCE. The MLP generator has widths 256/512 and discriminator 512/256; cGAN concatenates digit one-hot labels. DCGAN uses transposed convolutions 1→7→14→28 and a strided discriminator with BatchNorm.

Smoothing changes the discriminator's real target to 0.9; the generator target stays 1. Instance noise adds independent Gaussian pixel noise to discriminator inputs, annealed from 0.15 to zero at update 751. Recipes were tested separately, with paired seeds and a separate noise stream. Equal update counts do not imply equal compute; cGAN has label supervision.

A CNN digit classifier was trained on 55,000 MNIST training examples, calibrated on 5,000 and checked on the official test set (98.86% test accuracy; 99.80% accuracy on the 96.27% accepted). At initialization and every 100 updates, the same 2,000 latent inputs were evaluated; cGAN received 200 requests per digit. An assignment requires calibrated posterior ≥0.90. Coverage counts digits with at least 20 accepted assignments; effective modes are exp(entropy) among accepted samples, or zero if none are accepted. Label match is confident correct requests divided by all requests.

Feature precision and recall use L2-normalized 64-dimensional classifier embeddings and 2,000 balanced held-out real examples, with fifth-nearest-neighbor radii. Precision is the fraction of generated features inside any real ball; recall reverses the direction. All generated examples count, including rejected ones. A real-versus-real reference scored 95.45% precision and 94.50% recall. Reproducibility is numerical rather than bitwise; the released records contain endpoint metrics, not the classifier, embeddings, trajectories or raw samples.

## Initial results at update 1,500

Each entry is the mean over seeds 17, 42, 123; counts list the individual seeds. Percentages are percentages of generated images except cGAN match, which is a percentage of requests.

| Model | Recipe | Covered by seed | Mean / 10 | Effective modes | Accepted | Feature precision | Feature recall | Label match |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Vanilla | Baseline | 1, 1, 0 | 0.67 | 1.00 | 7.15% | 70.48% | 0.00% | — |
| Vanilla | Smoothing | 2, 3, 3 | 2.67 | 2.44 | 16.10% | 58.82% | 0.00% | — |
| Vanilla | Noise | 2, 1, 1 | 1.33 | 1.24 | 23.38% | 85.12% | 0.00% | — |
| cGAN | Baseline | 1, 0, 1 | 0.67 | 1.00 | 7.12% | 81.23% | 0.00% | 0.60% |
| cGAN | Smoothing | 2, 1, 1 | 1.33 | 1.11 | 39.78% | 66.23% | 0.00% | 3.57% |
| cGAN | Noise | 1, 1, 1 | 1.00 | 1.00 | 16.55% | 61.53% | 0.00% | 1.60% |
| DCGAN | Baseline | 0, 0, 0 | 0.00 | 1.00 | 0.42% | 50.40% | 0.00% | — |
| DCGAN | Smoothing | 1, 1, 1 | 1.00 | 1.00 | 31.42% | 41.50% | 0.00% | — |
| DCGAN | Noise | 1, 0, 1 | 0.67 | 1.00 | 3.35% | 50.62% | 0.00% | — |

All confident initial DCGAN endpoint assignments were digit 8. At initialization all three DCGAN seeds had 100% feature precision but no accepted digits or feature recall: a concentrated distribution can land inside broad reference neighborhoods while missing the reference support.

## Matched-context follow-up

The initial DCGAN fed mixed real/fake examples through the discriminator for its update, but fake-only examples for its generator update. The follow-up used mixed real/fake batches for both updates, preserving the other protocol choices and frozen classifier and reference features. It repeated the three recipes and three seeds (9 runs).

| Recipe | Covered by seed | Mean / 10 | Effective modes | Accepted | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 9, 10, 10 | 9.67 | 8.97 | 46.93% | 68.00% | 85.07% |
| Smoothing | 9, 10, 10 | 9.67 | 9.19 | 47.78% | 67.53% | 84.83% |
| Noise | 9, 10, 10 | 9.67 | 8.78 | 47.25% | 68.13% | 83.22% |

Per matched seed and recipe, coverage increased by 8–10 digits and recall by 77.50–87.55 percentage points. This is an exploratory implementation-specific comparison, not proof that BatchNorm context is the only possible cause. See `data/` for both sets of seed-level endpoints; `summarize.py` recomputes means.

## Limitations and failures

Only three seeds support descriptive comparisons, not strong population-level inference. Thresholded class coverage says little about within-digit diversity; classifier confidence may be unreliable on generated inputs. Feature metrics depend on a single classifier, embedding and neighborhood radius; high precision alone can coexist with collapse. cGAN uses label supervision and balanced requests, and architectures have different costs. Short-horizon failure may reflect slow convergence: the source's separate 9,000-update experiment found substantially higher Vanilla coverage and nonzero recall, while seven dense cGAN runs still collapsed. MNIST is simple and results need not generalize. The shipped endpoint extracts cannot independently replay feature memberships or the zero-recall claim over all checkpoints; full scoring arrays and checkpoints are not included.
