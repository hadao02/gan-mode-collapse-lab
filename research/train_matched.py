#!/usr/bin/env python3
"""Train and measure paired MNIST GAN experiments on one PyTorch runtime."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
from time import monotonic

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

MODELS = ("vanilla", "cgan", "dcgan")
RECIPES = ("baseline", "label-smoothing", "instance-noise")
SEEDS = (17, 42, 123)
LATENT = 64
BATCH = 128
CONFIDENCE = 0.90
COVERAGE = 0.01
NEIGHBORS = 5
EVALUATOR_SEED = 6851
EVAL_SEED = 9419
MNIST_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def encoded(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def emit(event, **fields):
    print(encoded({"event": event, **fields}), flush=True)


def metric(name, series, step, value):
    emit("metric", name=name, series=series, step=step, value=value)


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_mnist(folder, device):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = []
    for filename, expected in MNIST_MD5.items():
        path = folder / filename
        if not path.exists():
            raise FileNotFoundError(f"Place the MNIST archive in {folder}: {filename}")
        data = path.read_bytes()
        if hashlib.md5(data).hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for cached {filename}")
        raw = gzip.decompress(data)
        magic, count = struct.unpack_from(">II", raw)
        if magic == 2051:
            assert struct.unpack_from(">II", raw, 8) == (28, 28)
            values = np.frombuffer(raw[16:], dtype=np.uint8).reshape(count, 1, 28, 28)
        else:
            assert magic == 2049 and len(raw) == count + 8
            values = np.frombuffer(raw[8:], dtype=np.uint8)
        arrays.append(torch.from_numpy(values.copy()).to(device))
    train_x, train_y, test_x, test_y = arrays
    assert len(train_x) == len(train_y) == 60000 and len(test_x) == len(test_y) == 10000
    return train_x, train_y.long(), test_x, test_y.long()


def scaled(images):
    return images.float().mul_(2 / 255).sub_(1)


def rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def append_label(values, labels, conditional):
    return torch.cat((values, F.one_hot(labels, 10).to(values.dtype)), 1) if conditional else values


class MLPGenerator(nn.Module):
    def __init__(self, conditional):
        super().__init__()
        self.conditional = conditional
        self.layers = nn.Sequential(
            nn.Linear(LATENT + 10 * conditional, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 784), nn.Tanh(),
        )

    def forward(self, z, labels):
        return self.layers(append_label(z, labels, self.conditional)).reshape(-1, 1, 28, 28)


class MLPDiscriminator(nn.Module):
    def __init__(self, conditional):
        super().__init__()
        self.conditional = conditional
        self.layers = nn.Sequential(
            nn.Linear(784 + 10 * conditional, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1),
        )

    def forward(self, images, labels):
        return self.layers(append_label(images.flatten(1), labels, self.conditional)).flatten()


class DCGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(LATENT, 128, 7, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False), nn.Tanh(),
        )

    def forward(self, z, labels):
        return self.layers(z[:, :, None, None])


class DCDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 7, bias=False),
        )

    def forward(self, images, labels):
        return self.layers(images).flatten()


def dcgan_weights(layer):
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(layer.weight, 0, 0.02)
    if isinstance(layer, nn.BatchNorm2d):
        nn.init.normal_(layer.weight, 1, 0.02)
        nn.init.zeros_(layer.bias)


def models(kind, seed, device):
    torch.manual_seed(seed)
    if kind == "dcgan":
        generator, discriminator = DCGenerator(), DCDiscriminator()
        for model in (generator, discriminator):
            model.apply(dcgan_weights).to(device, memory_format=torch.channels_last)
    else:
        generator = MLPGenerator(kind == "cgan").to(device)
        discriminator = MLPDiscriminator(kind == "cgan").to(device)
    return generator, discriminator


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 64), nn.ReLU(),
        )
        self.classify = nn.Linear(64, 10)

    def forward(self, images):
        features = self.features(images)
        return self.classify(features), features


@torch.no_grad()
def classifier_outputs(classifier, images):
    logits, features = zip(*(classifier(batch) for batch in images.split(256)))
    return torch.cat(logits), F.normalize(torch.cat(features), dim=1)


def classifier_temperature(logits, labels):
    # Fit one temperature on held-out training images by scalar cross-entropy.
    temperatures = torch.linspace(0.25, 2, 176, device=logits.device)
    nll = -(logits / temperatures[:, None, None]).log_softmax(2)
    nll = nll.gather(2, labels[None, :, None].expand(len(temperatures), -1, 1))
    return temperatures[nll.mean((1, 2)).argmin()].item()


def fit_evaluator(data, output, device, smoke):
    train_x, train_y, test_x, test_y = data
    torch.manual_seed(EVALUATOR_SEED)
    classifier = DigitClassifier().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001, fused=device.type == "cuda")
    split_rng = rng(device, EVALUATOR_SEED)
    order = torch.randperm(len(train_x), generator=split_rng, device=device)
    validation, training = order[:5000], order[5000:]
    for epoch in range(1, (1 if smoke else 5) + 1):
        shuffled = training[torch.randperm(len(training), generator=split_rng, device=device)]
        for indexes in (shuffled[:512] if smoke else shuffled).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(classifier(scaled(train_x[indexes]))[0], train_y[indexes])
            loss.backward()
            optimizer.step()
        classifier.eval()
        with torch.no_grad():
            logits, _ = classifier_outputs(classifier, scaled(train_x[validation]))
            accuracy = (logits.argmax(1) == train_y[validation]).float().mean().item()
        metric("Digit classifier validation accuracy", "Evaluator", epoch, accuracy)
        classifier.train()
    classifier.eval()
    validation_logits, _ = classifier_outputs(classifier, scaled(train_x[validation]))
    temperature = classifier_temperature(validation_logits, train_y[validation])
    test_logits, test_features = classifier_outputs(classifier, scaled(test_x))
    correct = test_logits.argmax(1) == test_y
    accepted = (test_logits / temperature).softmax(1).amax(1) >= CONFIDENCE
    accuracy = correct.float().mean().item()
    if not smoke and accuracy < 0.98:
        raise RuntimeError(f"Digit evaluator missed its 98% test accuracy gate ({accuracy:.4f})")
    probe_rng = rng(device, EVAL_SEED)
    order = torch.randperm(len(test_x), generator=probe_rng, device=device)
    per_digit = 20 if smoke else 200
    selected = torch.stack([order[test_y[order] == digit][:2 * per_digit] for digit in range(10)])
    reference = selected[:, :per_digit].flatten()
    real_probe = selected[:, per_digit:].flatten()
    real_features = test_features[reference]
    real_radii = manifold_radii(real_features)
    real_precision, real_recall = feature_metrics(test_features[real_probe], real_features, real_radii)
    model_path = output / "digit-classifier.pt"
    torch.save(classifier.state_dict(), model_path)
    evidence = output / "real-reference.npz"
    np.savez_compressed(
        evidence, features=real_features.cpu().numpy(), indices=reference.cpu().numpy(),
        labels=test_y[reference].cpu().numpy(), probe_features=test_features[real_probe].cpu().numpy(),
        probe_indices=real_probe.cpu().numpy(),
    )
    save_grid(scaled(test_x[reference].reshape(10, per_digit, 1, 28, 28)[:, :10].reshape(-1, 1, 28, 28)),
              output / "real-samples.png")
    info = dict(
        test_accuracy=accuracy, test_confident_fraction=accepted.float().mean().item(),
        test_accuracy_among_confident=(correct[accepted].float().mean().item() if accepted.any() else None),
        temperature=temperature, classifier_sha256=sha256(model_path),
        reference_sha256=sha256(evidence), reference_samples=len(reference),
        real_vs_real_feature_precision=real_precision.float().mean().item(),
        real_vs_real_feature_recall=real_recall.float().mean().item(),
    )
    write_json(output / "evaluator.json", info)
    emit("evaluator", **info)
    return classifier, temperature, real_features, real_radii


def manifold_radii(features):
    distances = torch.cdist(features, features)
    distances.fill_diagonal_(math.inf)
    return distances.kthvalue(NEIGHBORS, dim=1).values


def feature_metrics(fake, real, real_radii):
    distances = torch.cdist(fake, real)
    precision = (distances <= real_radii[None, :]).any(1)
    recall = (distances <= manifold_radii(fake)[:, None]).any(0)
    return precision, recall


def save_grid(images, filename):
    pixels = ((images.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    canvas = np.full((300, 300), 40, dtype=np.uint8)
    for index, image in enumerate(pixels[:100, 0].numpy()):
        row, column = divmod(index, 10)
        canvas[row * 30:row * 30 + 28, column * 30:column * 30 + 28] = image
    Image.fromarray(canvas).save(filename)


@torch.no_grad()
def evaluate(generator, classifier, temperature, real, radii, z, grid_z, labels, step, final, folder, conditional):
    generator.eval()
    images = torch.cat([generator(noise, digits) for noise, digits in zip(z.split(256), labels.split(256))])
    logits, features = classifier_outputs(classifier, images)
    confidence, predictions = (logits / temperature).softmax(1).max(1)
    accepted = confidence >= CONFIDENCE
    assigned = torch.where(accepted, predictions, 10)
    counts = torch.bincount(assigned, minlength=11)[:10]
    probs = counts[counts > 0].double() / counts.sum().clamp(min=1)
    prevalence = counts / len(z)
    precision, recall = feature_metrics(features, real, radii)
    row = dict(
        eval_samples=len(z), covered_modes=int((prevalence >= COVERAGE).sum()),
        accepted_fraction=accepted.float().mean().item(), mode_counts=counts.tolist(),
        effective_modes=(-torch.sum(probs * probs.log())).exp().item() if len(probs) else 0.0,
        dominant_fraction=prevalence.max().item(),
        feature_precision=precision.float().mean().item(), feature_recall=recall.float().mean().item(),
        label_accuracy=None, label_confusion=None,
    )
    if conditional:
        row["label_accuracy"] = (assigned == labels).float().mean().item()
        row["label_confusion"] = torch.bincount(labels * 11 + assigned, minlength=110).reshape(10, 11).tolist()
    if final:
        grid_labels = torch.arange(10, device=z.device).repeat_interleave(10)
        save_grid(generator(grid_z, grid_labels), folder / "samples.png")
        np.savez_compressed(
            folder / "final-evaluation.npz", features=features.cpu().numpy(), logits=logits.cpu().numpy(),
            precision=precision.cpu().numpy(), recall=recall.cpu().numpy(),
            requested=labels.cpu().numpy() if conditional else np.empty(0, dtype=np.int64),
        )
    generator.train()
    return row


def train_run(kind, recipe, seed, data, evaluator, args, device):
    identity = dict(model=kind, recipe=recipe, seed=seed)
    name = f"{kind}-{recipe}-{seed}"
    folder = args.output / "runs" / name
    if (folder / "run.json").is_file():
        completed = json.loads((folder / "run.json").read_text())
        if completed.get("status") == "completed":
            for artifact, digest in completed["sha256"].items():
                if sha256(folder / artifact) != digest:
                    raise ValueError(f"Checksum mismatch on completed {name}/{artifact}")
            emit("run_skipped", **identity)
            return completed
    if folder.exists():
        attempts = args.output / "attempts"
        attempts.mkdir(exist_ok=True)
        attempt = len(list(attempts.glob(f"{name}-*"))) + 1
        folder.rename(attempts / f"{name}-{attempt:02d}")
    folder.mkdir(parents=True)
    started = monotonic()
    emit("run_start", **identity)
    write_json(folder / "run.json", dict(status="running", **identity))
    train_x, train_y, _, _ = data
    generator, discriminator = models(kind, seed, device)
    optim_g, optim_d = [
        torch.optim.Adam(module.parameters(), lr=0.0002, betas=(0.5, 0.999), fused=device.type == "cuda")
        for module in (generator, discriminator)
    ]
    sample_rng = rng(device, seed + 10_000)
    noise_rng = rng(device, seed + 20_000)
    evaluation_rng = rng(device, EVAL_SEED)
    per_digit = 20 if args.smoke else 200
    eval_z = torch.randn((per_digit * 10, LATENT), device=device, generator=evaluation_rng)
    grid_z = torch.randn((100, LATENT), device=device, generator=evaluation_rng)
    eval_labels = torch.arange(10, device=device).repeat_interleave(per_digit)
    ones = torch.ones(BATCH, device=device)
    real_target = ones * (0.9 if recipe == "label-smoothing" else 1.0)
    fake_target = torch.zeros_like(ones)
    bce = nn.functional.binary_cross_entropy_with_logits
    series = f"{kind} / {recipe} / seed {seed}"
    updates = []

    def snapshot(step, writer, handle):
        loss_g = loss_d = None
        if updates:
            losses = torch.stack(updates).cpu().numpy()
            first_step = step - len(losses) + 1
            writer.writerows((index, float(g), float(d), float(sigma))
                             for index, (g, d, sigma) in enumerate(losses, first_step))
            loss_g, loss_d = map(float, losses.mean(0)[:2])
            updates.clear()
        row = evaluate(generator, *evaluator, eval_z, grid_z, eval_labels,
                       step, step == args.steps, folder, kind == "cgan")
        row.update(identity, step=step, loss_g=loss_g, loss_d=loss_d, elapsed_seconds=monotonic() - started)
        handle.write(encoded(row) + "\n")
        handle.flush()
        emit("checkpoint", **row)
        for key, label in (
            ("covered_modes", "Covered MNIST digits"), ("accepted_fraction", "Confident digit fraction"),
            ("feature_precision", "MNIST feature precision"), ("feature_recall", "MNIST feature recall"),
            ("loss_g", "Generator BCE"), ("loss_d", "Discriminator BCE"),
        ):
            if row[key] is not None:
                metric(label, series, step, row[key])

    with (folder / "metrics.jsonl").open("x") as handle, gzip.open(folder / "updates.csv.gz", "wt") as compressed:
        writer = csv.writer(compressed)
        writer.writerow(("step", "loss_g", "loss_d", "instance_noise_sigma"))
        snapshot(0, writer, handle)
        for step in range(1, args.steps + 1):
            indexes = torch.randint(len(train_x), (BATCH,), device=device, generator=sample_rng)
            labels = train_y[indexes]
            real = scaled(train_x[indexes])
            z = torch.randn((BATCH, LATENT), device=device, generator=sample_rng)
            fake = generator(z, labels)
            sigma = 0.15 * max(0, 1 - (step - 1) / (args.steps / 2)) if recipe == "instance-noise" else 0.0
            if sigma:
                perturbations = torch.randn((3, *real.shape), device=device, generator=noise_rng) * sigma
                disc_real, disc_fake, gen_fake = real + perturbations[0], fake.detach() + perturbations[1], fake + perturbations[2]
            else:
                disc_real, disc_fake, gen_fake = real, fake.detach(), fake
            optim_d.zero_grad(set_to_none=True)
            disc_input = torch.cat((disc_real, disc_fake))
            if kind == "dcgan":
                disc_input = disc_input.contiguous(memory_format=torch.channels_last)
            logits_real, logits_fake = discriminator(disc_input, labels.repeat(2)).chunk(2)
            loss_d = (bce(logits_real, real_target) + bce(logits_fake, fake_target)) / 2
            loss_d.backward()
            optim_d.step()
            discriminator.requires_grad_(False)
            optim_g.zero_grad(set_to_none=True)
            if kind == "dcgan":
                # Keep the BatchNorm input composition consistent across the two updates.
                gen_input = torch.cat((disc_real, gen_fake)).contiguous(memory_format=torch.channels_last)
                gen_logits = discriminator(gen_input, labels.repeat(2))[BATCH:]
            else:
                gen_logits = discriminator(gen_fake, labels)
            loss_g = bce(gen_logits, ones)
            loss_g.backward()
            optim_g.step()
            discriminator.requires_grad_(True)
            updates.append(torch.stack((loss_g.detach(), loss_d.detach(), ones.new_tensor(sigma))))
            if step % args.interval == 0 or step == args.steps:
                snapshot(step, writer, handle)
                compressed.flush()

    completed = dict(
        **identity, status="completed", updates=args.steps, elapsed_seconds=monotonic() - started,
        generator_parameters=sum(p.numel() for p in generator.parameters()),
        discriminator_parameters=sum(p.numel() for p in discriminator.parameters()),
        sha256={path.name: sha256(path) for path in sorted(folder.iterdir()) if path.name != "run.json"},
    )
    write_json(folder / "run.json", completed)
    emit("run_complete", **completed)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("mnist-cache"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--recipes", choices=RECIPES, nargs="+", default=RECIPES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.interval < 1:
        parser.error("steps and interval must be positive")
    if args.smoke:
        args.steps = min(args.steps, 4)
        args.interval = min(args.interval, 2)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but no GPU is available")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    names = [(model, recipe, seed) for model in args.models for seed in args.seeds for recipe in args.recipes]
    config = dict(
        schema_version=1, experiment="MNIST GAN mode collapse", smoke=args.smoke,
        device=args.device, torch=str(torch.__version__),
        trainer_sha256=sha256(Path(__file__)), steps=args.steps, interval=args.interval, batch_size=BATCH,
        latent_size=LATENT, learning_rate=0.0002, betas=[0.5, 0.999],
        evaluator_seed=EVALUATOR_SEED, evaluation_seed=EVAL_SEED,
        confidence_threshold=CONFIDENCE, minimum_mode_fraction=COVERAGE, neighbors=NEIGHBORS,
        dcgan_discriminator_batch_context="mixed real and fake for both updates",
        mnist_md5=MNIST_MD5,
    )
    record = args.output / "config.json"
    if record.exists() and json.loads(record.read_text()) != config:
        parser.error("output directory belongs to a different configuration")
    write_json(record, config)
    emit("run_config", title="MNIST GAN mode collapse", method="Paired MNIST runs with baseline, label smoothing and annealed instance noise.",
         variables={"Updates per run": str(args.steps), "Runs": str(len(names)), "Batch size": str(BATCH)})
    emit("start", device=args.device, smoke=args.smoke)
    data = read_mnist(args.data, device)
    evaluator_file = args.output / "evaluator.json"
    if evaluator_file.is_file():
        info = json.loads(evaluator_file.read_text())
        classifier_path = args.output / "digit-classifier.pt"
        reference_path = args.output / "real-reference.npz"
        if sha256(classifier_path) != info["classifier_sha256"] or sha256(reference_path) != info["reference_sha256"]:
            raise ValueError("Persisted evaluator files do not match their checksums")
        classifier = DigitClassifier().to(device, memory_format=torch.channels_last)
        classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=True))
        classifier.eval()
        with np.load(reference_path) as evidence:
            real = torch.from_numpy(evidence["features"]).to(device)
        evaluator = classifier, info["temperature"], real, manifold_radii(real)
        emit("evaluator_reused", **info)
    else:
        evaluator = fit_evaluator(data, args.output, device, args.smoke)
    for identity in names:
        train_run(*identity, data, evaluator, args, device)
    runs = [json.loads(path.read_text()) for path in sorted((args.output / "runs").glob("*/run.json"))]
    write_json(args.output / "manifest.json", dict(config=config, runs=runs))
    emit("study_complete", completed=sum(row["status"] == "completed" for row in runs))


if __name__ == "__main__":
    main()
