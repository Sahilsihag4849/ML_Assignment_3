"""
Q1 - Why does an MLP perform poorly on CIFAR10?

(a) Hypothesis H1 (chosen reason): the MLP has no spatial prior (no locality,
    no weight sharing, no translation invariance). It must learn every pattern
    separately at every position, so it fits the training set but generalises
    badly.
    Alternative H2: the MLP is simply capacity / optimisation limited
    (it cannot even fit the training data well -> it underfits).

    Three models, all with ~the same number of parameters and the SAME
    training budget (epochs, optimiser, LR, schedule, batch size):
        1. MLP                         - baseline
        2. MLP + translation aug       - the spatial prior is given through the DATA
        3. CNN                         - the spatial prior is given through the ARCHITECTURE
    Predictions:
        H1 -> MLP train acc >> val acc; aug and CNN raise val acc.
        H2 -> MLP train acc is low;    aug would make fitting even harder.

(b) Memorisation: a large MLP is trained on labels where 40% of the training
    images got a random WRONG label. We track, every epoch, how well it fits
    the clean examples, the noisy examples (memorisation) and the validation set.

Run:  python q1_mlp.py
"""
import copy

import numpy as np
import torch

from config import SEED, CKPT_DIR, DEVICE
from common.data import load_cifar10, Normalizer, to_float
from common.models import MLP, SimpleCNN, mlp_width_matching
from common.training import make_prepare, train_classifier, evaluate, predict_logits
from common.utils import set_seed, get_logger, count_params, save_json, Timer
from common.plotting import plt, save_fig, plot_curves, SERIES, TEXT_MUTED

Q = "q1"
log = get_logger(Q)

# ---- shared training budget for part (a) ----
EPOCHS_A = 30
LR = 1e-3
WEIGHT_DECAY = 5e-4
BATCH_SIZE = 128
CNN_WIDTH = 64

# ---- part (b) ----
NOISE_FRACTION = 0.40
MEMO_HIDDEN = (2048, 2048)
EPOCHS_B = 150
LR_B = 5e-4


# =============================================================================
# Part (a)
# =============================================================================
def part_a(data, normalizer):
    log.info("=" * 70 + "\nQ1(a): MLP vs MLP+aug vs CNN at matched parameter count\n" + "=" * 70)

    cnn_params = count_params(SimpleCNN(CNN_WIDTH))
    h = mlp_width_matching(cnn_params, n_hidden_layers=2)

    # name -> (model builder, prepare function)
    setups = {
        "MLP":                 (lambda: MLP(hidden=(h, h)), make_prepare(normalizer)),
        "MLP + translation aug": (lambda: MLP(hidden=(h, h)), make_prepare(normalizer, augment=True)),
        "CNN":                 (lambda: SimpleCNN(CNN_WIDTH), make_prepare(normalizer)),
    }

    histories, summary = {}, {}
    for name, (build, prepare) in setups.items():
        set_seed(SEED)
        model = build()
        n_params = count_params(model)
        log.info(f"--- {name}: {n_params:,} parameters ---")
        with Timer() as t:
            hist = train_classifier(model, data["train"], data["val"], prepare,
                                    epochs=EPOCHS_A, lr=LR, weight_decay=WEIGHT_DECAY,
                                    batch_size=BATCH_SIZE, logger=log, tag=name)

        # Clean (no-augmentation, eval-mode) accuracy on the full training set
        train_eval = evaluate(model, *data["train"], make_prepare(normalizer))
        test = evaluate(model, *data["test"], make_prepare(normalizer))
        summary[name] = {
            "architecture": str(model),
            "params": n_params,
            "train_acc_eval_mode": train_eval["acc"],
            "final_val_acc": hist[-1]["val_acc"],
            "best_val_acc": max(r["val_acc"] for r in hist),
            "generalisation_gap": train_eval["acc"] - hist[-1]["val_acc"],
            "test_acc": test["acc"],
            "test_loss": test["loss"],
            "train_minutes": t.seconds / 60,
        }
        histories[name] = hist
        log.info(f"{name}: train(eval) {train_eval['acc']:.4f} | val {hist[-1]['val_acc']:.4f} "
                 f"| test {test['acc']:.4f}")
        torch.save(model.state_dict(), CKPT_DIR / f"q1a_{name.replace(' ', '_').replace('+', 'plus')}.pt")

    config = {"epochs": EPOCHS_A, "lr": LR, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE,
              "optimizer": "AdamW", "schedule": "cosine", "mlp_hidden": [h, h], "cnn_width": CNN_WIDTH}
    save_json({"config": config, "summary": summary, "histories": histories}, Q, "q1a_results.json")
    plot_curves(histories, Q, "q1a_curves", "Q1(a): parameter-matched MLP / MLP+aug / CNN")
    _plot_gap_bars(summary)
    return summary


def _plot_gap_bars(summary):
    """Train (eval mode) vs validation accuracy for each model."""
    names = list(summary)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    train = [summary[n]["train_acc_eval_mode"] for n in names]
    val = [summary[n]["final_val_acc"] for n in names]
    ax.bar(x - 0.2, train, 0.38, color=SERIES[0], label="train (eval mode)")
    ax.bar(x + 0.2, val, 0.38, color=SERIES[1], label="validation")
    for i in range(len(names)):
        ax.text(x[i] - 0.2, train[i] + 0.01, f"{train[i]:.2f}", ha="center", fontsize=8, color=TEXT_MUTED)
        ax.text(x[i] + 0.2, val[i] + 0.01, f"{val[i]:.2f}", ha="center", fontsize=8, color=TEXT_MUTED)
    ax.set_xticks(x, names)
    ax.set(ylim=(0, 1.08), ylabel="accuracy", title="Q1(a): fit vs generalisation after 30 epochs")
    ax.legend(loc="upper left")
    save_fig(fig, Q, "q1a_train_vs_val")


# =============================================================================
# Part (b)
# =============================================================================
def make_noisy_labels(y_true: torch.Tensor, fraction: float, seed: int):
    """
    Replace `fraction` of the labels with a random DIFFERENT class.
    Returns (noisy labels, boolean mask of which examples were corrupted).
    """
    g = torch.Generator().manual_seed(seed)
    n = len(y_true)
    noisy_mask = torch.zeros(n, dtype=torch.bool)
    noisy_mask[torch.randperm(n, generator=g)[:int(fraction * n)]] = True
    # shift by 1..9 so the new label is always wrong
    shift = torch.randint(1, 10, (n,), generator=g)
    y_cpu = y_true.cpu()
    y_noisy = torch.where(noisy_mask, (y_cpu + shift) % 10, y_cpu)
    return y_noisy.to(y_true.device), noisy_mask.to(y_true.device)


def part_b(data, normalizer):
    log.info("=" * 70 + f"\nQ1(b): memorisation with {NOISE_FRACTION:.0%} label noise\n" + "=" * 70)
    x_train, y_true = data["train"]
    y_noisy, noisy_mask = make_noisy_labels(y_true, NOISE_FRACTION, SEED)
    clean_mask = ~noisy_mask
    log.info(f"corrupted labels: {noisy_mask.sum().item()} / {len(y_true)}")
    prepare = make_prepare(normalizer)

    results = {}
    # Run 1: noisy labels (the memorisation experiment)
    # Run 2: same model on the true labels (control)
    for run_name, y_used in [("noisy labels (40%)", y_noisy), ("clean labels (control)", y_true)]:
        set_seed(SEED)
        model = MLP(hidden=MEMO_HIDDEN)
        best = {"val_acc": -1.0, "state": None, "epoch": 0}

        def measure(m, epoch):
            """Called after every epoch: how much of each subset is fitted?"""
            logits = predict_logits(m, x_train, prepare)
            pred = logits.argmax(1)
            loss = torch.nn.functional.cross_entropy(logits, y_noisy, reduction="none")
            metrics = {
                # clean subset: label is correct
                "clean_subset_acc": (pred[clean_mask] == y_true[clean_mask]).float().mean().item(),
                # noisy subset: predicting the WRONG assigned label = memorisation
                "noisy_subset_fit_wrong_label": (pred[noisy_mask] == y_noisy[noisy_mask]).float().mean().item(),
                # noisy subset: still predicting the TRUE class = learned structure wins
                "noisy_subset_true_label_acc": (pred[noisy_mask] == y_true[noisy_mask]).float().mean().item(),
                "clean_subset_loss": loss[clean_mask].mean().item(),
                "noisy_subset_loss": loss[noisy_mask].mean().item(),
            }
            val_acc = evaluate(m, *data["val"], prepare)["acc"]
            if val_acc > best["val_acc"]:
                best.update(val_acc=val_acc, epoch=epoch,
                            state=copy.deepcopy({k: v.cpu() for k, v in m.state_dict().items()}))
            return metrics

        with Timer() as t:
            hist = train_classifier(model, (x_train, y_used), data["val"], prepare,
                                    epochs=EPOCHS_B, lr=LR_B, weight_decay=0.0, schedule="constant",
                                    batch_size=BATCH_SIZE, logger=log, tag=run_name,
                                    epoch_callback=measure)

        test_final = evaluate(model, *data["test"], prepare)["acc"]
        model.load_state_dict(best["state"])
        test_best = evaluate(model, *data["test"], prepare)["acc"]
        results[run_name] = {"params": count_params(model), "history": hist,
                             "best_val_epoch": best["epoch"], "best_val_acc": best["val_acc"],
                             "test_acc_final_epoch": test_final,
                             "test_acc_at_best_val_epoch": test_best,
                             "train_minutes": t.seconds / 60}
        log.info(f"{run_name}: best val {best['val_acc']:.4f} @ epoch {best['epoch']} | "
                 f"test(final) {test_final:.4f} | test(best-val epoch) {test_best:.4f}")

    analysis = _analyse_memorisation(results["noisy labels (40%)"]["history"])
    results["analysis"] = analysis
    config = {"noise_fraction": NOISE_FRACTION, "hidden": MEMO_HIDDEN, "epochs": EPOCHS_B,
              "lr": LR_B, "weight_decay": 0.0, "schedule": "constant", "batch_size": BATCH_SIZE}
    save_json({"config": config, "results": results}, Q, "q1b_results.json")
    _plot_memorisation(results)
    return results


def _analyse_memorisation(hist):
    """Pull out the key epochs from the training trajectory."""
    val = np.array([h["val_acc"] for h in hist])
    memo = np.array([h["noisy_subset_fit_wrong_label"] for h in hist])
    clean = np.array([h["clean_subset_acc"] for h in hist])
    peak = int(val.argmax())

    def first_epoch_above(arr, thr):
        idx = np.where(arr >= thr)[0]
        return int(idx[0]) + 1 if len(idx) else None

    table_epochs = sorted({1, 3, 5, 10, peak + 1, 20, 40, 60, 80, 100, 125, len(hist)})
    table = [{"epoch": e,
              "val_acc": hist[e - 1]["val_acc"],
              "clean_subset_acc": hist[e - 1]["clean_subset_acc"],
              "noisy_fit_wrong_label": hist[e - 1]["noisy_subset_fit_wrong_label"],
              "noisy_true_label_acc": hist[e - 1]["noisy_subset_true_label_acc"],
              "clean_loss": hist[e - 1]["clean_subset_loss"],
              "noisy_loss": hist[e - 1]["noisy_subset_loss"]}
             for e in table_epochs if e <= len(hist)]
    analysis = {
        "peak_val_epoch": peak + 1,
        "peak_val_acc": float(val[peak]),
        "final_val_acc": float(val[-1]),
        "memorisation_at_peak": float(memo[peak]),
        "clean_fit_at_peak": float(clean[peak]),
        "first_epoch_memorisation_25pct": first_epoch_above(memo, 0.25),
        "first_epoch_memorisation_50pct": first_epoch_above(memo, 0.50),
        "first_epoch_memorisation_90pct": first_epoch_above(memo, 0.90),
        "table": table,
    }
    log.info(f"memorisation analysis: { {k: v for k, v in analysis.items() if k != 'table'} }")
    for row in table:
        log.info("  " + " | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    return analysis


def _plot_memorisation(results):
    hist = results["noisy labels (40%)"]["history"]
    control = results["clean labels (control)"]["history"]
    ep = [h["epoch"] for h in hist]
    peak = results["analysis"]["peak_val_epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.plot(ep, [h["clean_subset_acc"] for h in hist], color=SERIES[0], label="train, clean-label subset (acc)")
    ax.plot(ep, [h["noisy_subset_fit_wrong_label"] for h in hist], color=SERIES[1],
            label="train, noisy subset: predicts WRONG label (memorised)")
    ax.plot(ep, [h["noisy_subset_true_label_acc"] for h in hist], color=SERIES[2],
            label="train, noisy subset: predicts TRUE label")
    ax.plot(ep, [h["val_acc"] for h in hist], color=SERIES[6], label="validation acc")
    ax.plot(ep, [h["val_acc"] for h in control], color=SERIES[6], ls=":", label="validation acc, clean-label control")
    ax.axvline(peak, color=TEXT_MUTED, lw=1, ls="--")
    ax.text(peak + 1, 0.02, f"val peak (epoch {peak})", color=TEXT_MUTED, fontsize=8)
    ax.set(xlabel="epoch", ylabel="accuracy", ylim=(0, 1.02),
           title="Q1(b): what the MLP fits, epoch by epoch")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)  # below the plot

    ax = axes[1]
    ax.plot(ep, [h["clean_subset_loss"] for h in hist], color=SERIES[0], label="clean-label subset")
    ax.plot(ep, [h["noisy_subset_loss"] for h in hist], color=SERIES[1], label="noisy-label subset")
    ax.axvline(peak, color=TEXT_MUTED, lw=1, ls="--")
    ax.set(xlabel="epoch", ylabel="training loss (w.r.t. assigned label)", yscale="log",
           title="Per-subset training loss")
    ax.legend()
    save_fig(fig, Q, "q1b_memorisation")


# =============================================================================
if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    log.info(f"device={DEVICE}, seed={SEED}")
    data = load_cifar10()
    normalizer = Normalizer(data["train"][0])
    part_a(data, normalizer)
    part_b(data, normalizer)
    log.info("Q1 done.")