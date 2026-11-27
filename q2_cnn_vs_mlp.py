"""Q2: CNN vs parameter-matched MLP on clean, pixel-permuted and block-shuffled CIFAR-10."""
import numpy as np
import torch
from config import SEED, CKPT_DIR, CIFAR10_CLASSES
from common.data import (load_cifar10, Normalizer, to_float, make_pixel_permutation,
                         apply_pixel_permutation, block_shuffle)
from common.models import MLP, SimpleCNN, mlp_width_matching
from common.training import make_prepare, train_classifier, predict_logits
from common.metrics import confidence_report, per_class_accuracy, confusion_matrix
from common.utils import set_seed, get_logger, count_params, save_json, save_run, load_run, Timer
from common.plotting import plt, save_fig, plot_curves, image_grid, heatmap, SERIES, TEXT_MUTED

Q = "q2"; log = get_logger(Q)
EPOCHS = 15; WEIGHT_DECAY = 5e-4; BATCH_SIZE = 128
LR_GRID = [3e-4, 1e-3, 3e-3]; CNN_WIDTH = 64; BLOCK = 8
DIAGNOSTIC_BLOCKS = [16, 8, 4, 2]


def build_models():
    cnn_params = count_params(SimpleCNN(CNN_WIDTH))
    h = mlp_width_matching(cnn_params)
    builders = {"MLP": lambda: MLP(hidden=(h, h)), "CNN": lambda: SimpleCNN(CNN_WIDTH)}
    counts = {name: count_params(build()) for name, build in builders.items()}
    log.info("Parameter counts: %s (MLP width=%d; CNN=%d)", counts, h, cnn_params)
    if abs(counts["MLP"] - counts["CNN"]) / counts["CNN"] > .02:
        log.warning("Parameter matching differs by more than 2%%; inspect architecture/counts.")
    return builders, counts


def fixed_block_shuffled(x, block, seed):
    return block_shuffle(x, block, generator=torch.Generator().manual_seed(seed))


def train_and_test(name, build, prepare, lr, condition, sets):
    set_seed(SEED); model = build()
    cache = CKPT_DIR / "q2_runs" / f"{condition}_{name}_lr{lr}.pt"
    history = load_run(cache, model)
    if history is not None:
        log.info("Loaded cached run %s (val acc %.4f)", cache.name, history[-1]["val_acc"])
        return model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu")), history
    history = train_classifier(model, sets["train"], sets["val"], prepare,
        epochs=EPOCHS, lr=lr, weight_decay=WEIGHT_DECAY, batch_size=BATCH_SIZE,
        logger=log, tag=f"{condition}/{name}/lr={lr}")
    save_run(cache, model, history)
    return model, history


def test_report(model, x_test, y_test, prepare):
    logits = predict_logits(model, x_test, prepare)
    rep = confidence_report(logits, y_test)
    pred = logits.argmax(1).cpu().numpy(); y = y_test.cpu().numpy()
    rep["per_class_acc"] = dict(zip(CIFAR10_CLASSES, per_class_accuracy(pred, y)))
    rep["confusion"] = confusion_matrix(pred, y).tolist()
    rep["_confidence"] = torch.softmax(logits, 1).max(1).values.cpu().numpy()
    rep["_correct"] = (logits.argmax(1) == y_test).cpu().numpy()
    return rep


def plot_confidence_histograms(reports):
    fig, axes = plt.subplots(2, 3, figsize=(12, 5), sharex=True)
    bins = np.linspace(0, 1, 21)
    for r, name in enumerate(["MLP", "CNN"]):
        for c, cond in enumerate(["clean", "pixel-permuted", "block-shuffled"]):
            rep = reports[name][cond]; ax = axes[r, c]
            ax.hist(rep["_confidence"][rep["_correct"]], bins=bins, alpha=.8, label="correct")
            ax.hist(rep["_confidence"][~rep["_correct"]], bins=bins, alpha=.7, label="wrong")
            ax.set_title(f"{name} | {cond} | acc={rep['acc']:.2f}, ECE={rep['ece']:.3f}", fontsize=9)
            if r == 1: ax.set_xlabel("max softmax confidence")
    axes[0, 0].legend(); fig.suptitle("Test confidence: correct vs incorrect predictions")
    save_fig(fig, Q, "q2_confidence_histograms")


def plot_block_sweep(sweep):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    blocks = [32] + DIAGNOSTIC_BLOCKS
    for i, name in enumerate(["MLP", "CNN"]):
        ax.plot(range(len(blocks)), [sweep[name][b]["acc"] for b in blocks], "o-", color=SERIES[i], label=name)
    ax.set_xticks(range(len(blocks)), ["none"] + [f"{b}x{b}" for b in DIAGNOSTIC_BLOCKS])
    ax.axhline(.1, color=TEXT_MUTED, ls=":", lw=1); ax.set_ylim(0, 1)
    ax.set(xlabel="block size shuffled", ylabel="test accuracy", title="Clean-trained models: test-time block shuffle")
    ax.legend(); save_fig(fig, Q, "q2c_block_size_sweep")


def main():
    torch.backends.cudnn.benchmark = torch.cuda.is_available()
    log.info("Q2 device=%s seed=%s", torch.device("cuda" if torch.cuda.is_available() else "cpu"), SEED)
    data = load_cifar10(); normalizer = Normalizer(data["train"][0]); builders, param_counts = build_models()
    plot_examples(data)
    clean_prepare = make_prepare(normalizer)
    clean_models, clean_hist, best_lr, lr_sweep = {}, {}, {}, {}
    with Timer() as total_timer:
        # (a) LR sweep; validation only determines selection.
        for name, build in builders.items():
            lr_sweep[name] = {}; best_val = -1
            for lr in LR_GRID:
                model, hist = train_and_test(name, build, clean_prepare, lr, "clean", data)
                lr_sweep[name][str(lr)] = {"final_val_acc": hist[-1]["val_acc"], "best_val_acc": max(h["val_acc"] for h in hist)}
                if hist[-1]["val_acc"] > best_val:
                    best_val, best_lr[name] = hist[-1]["val_acc"], lr
                    clean_models[name], clean_hist[name] = model, hist
            torch.save(clean_models[name].state_dict(), CKPT_DIR / f"q2a_{name}_clean.pt")
            log.info("Selected %s LR=%g; sweep=%s", name, best_lr[name], lr_sweep[name])
        plot_curves(clean_hist, Q, "q2a_curves", "Q2(a): clean CIFAR-10, selected learning rates")

        # (b) Fixed global pixel permutation; same transform across all splits/images.
        perm = make_pixel_permutation(SEED)
        ptransform = lambda x: apply_pixel_permutation(x, perm)
        perm_prepare = make_prepare(normalizer, transform=ptransform)
        perm_models, perm_hist = {}, {}
        for name, build in builders.items():
            perm_models[name], perm_hist[name] = train_and_test(name, build, perm_prepare, best_lr[name], "pixel-permuted", data)
            torch.save(perm_models[name].state_dict(), CKPT_DIR / f"q2_{name}_pixel-permuted.pt")
        plot_curves(perm_hist, Q, "q2_curves_pixel_permuted", "Q2(b): pixel-permuted training")

        # (c) Random block ordering per training image; fixed deterministic val/test shuffle.
        block_prepare = make_prepare(normalizer, augment=lambda x: block_shuffle(x, BLOCK))
        block_sets = {"train": data["train"], "val": (fixed_block_shuffled(data["val"][0], BLOCK, SEED+1), data["val"][1])}
        block_test = fixed_block_shuffled(data["test"][0], BLOCK, SEED+2)
        block_models, block_hist = {}, {}
        for name, build in builders.items():
            block_models[name], block_hist[name] = train_and_test(name, build, block_prepare, best_lr[name], "block-shuffled", block_sets)
            torch.save(block_models[name].state_dict(), CKPT_DIR / f"q2_{name}_block-shuffled.pt")
        plot_curves(block_hist, Q, "q2_curves_block_shuffled", "Q2(c): 8x8 block-shuffled training")

    # Final test reports only after the LR selections are fixed.
    y_test = data["test"][1]
    models_by_cond = {"clean": clean_models, "pixel-permuted": perm_models, "block-shuffled": block_models}
    x_by_cond = {"clean": data["test"][0], "pixel-permuted": data["test"][0], "block-shuffled": block_test}
    prep_by_cond = {"clean": clean_prepare, "pixel-permuted": perm_prepare, "block-shuffled": block_prepare}
    reports = {n: {} for n in builders}
    for cond, mods in models_by_cond.items():
        for name, model in mods.items():
            rep = test_report(model, x_by_cond[cond], y_test, prep_by_cond[cond]); reports[name][cond] = rep
            log.info("TEST | %s | %-16s | acc %.4f | NLL %.3f | ECE %.4f", name, cond, rep["acc"], rep["nll"], rep["ece"])

    # Diagnostic: clean models evaluated on shuffled test images, without retraining.
    diagnostic = {name: {} for name in clean_models}
    for block in [32] + DIAGNOSTIC_BLOCKS:
        x = data["test"][0] if block == 32 else fixed_block_shuffled(data["test"][0], block, SEED+block)
        for name, model in clean_models.items():
            r = confidence_report(predict_logits(model, x, clean_prepare), y_test)
            diagnostic[name][block] = {"acc": r["acc"], "mean_confidence": r["mean_confidence"]}
    plot_block_sweep(diagnostic)

    # Results visualizations.
    conds = ["clean", "pixel-permuted", "block-shuffled"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for j, metric in enumerate(["acc", "mean_confidence"]):
        ax = axes[j]
        for i, name in enumerate(["MLP", "CNN"]):
            vals = [reports[name][c][metric] for c in conds]
            ax.bar(np.arange(3)+(i-.5)*.36, vals, .34, color=SERIES[i], label=name)
        ax.set_xticks(range(3), conds); ax.set_ylim(0, 1.05); ax.set_title("Test accuracy" if metric=="acc" else "Mean confidence")
        ax.legend()
    save_fig(fig, Q, "q2_test_results"); plot_confidence_histograms(reports)
    for name in builders:
        heatmap(np.array(reports[name]["block-shuffled"]["confusion"]), CIFAR10_CLASSES, CIFAR10_CLASSES,
                Q, f"q2c_confusion_{name}_block", f"{name}: trained and tested on block-shuffled", xlabel="predicted", ylabel="true")
    clean_reports = {n: {c: {k:v for k,v in r.items() if not k.startswith("_")} for c,r in reports[n].items()} for n in reports}
    save_json({"config":{"epochs":EPOCHS,"weight_decay":WEIGHT_DECAY,"batch_size":BATCH_SIZE,"lr_grid":LR_GRID,"block":BLOCK,"cnn_width":CNN_WIDTH},
        "param_counts":param_counts,"lr_sweep":lr_sweep,"selected_lr":best_lr,"test":clean_reports,
        "diagnostic_block_sweep":diagnostic,"histories":{"clean":clean_hist,"pixel-permuted":perm_hist,"block-shuffled":block_hist},
        "total_minutes":total_timer.seconds/60}, Q, "q2_results.json")
    log.info("Q2 complete.")


def plot_examples(data):
    x = to_float(data["test"][0][:8]); perm = make_pixel_permutation(SEED)
    rows = [x, apply_pixel_permutation(x, perm), block_shuffle(x, 8, torch.Generator().manual_seed(0)), block_shuffle(x, 4, torch.Generator().manual_seed(0))]
    imgs = torch.cat(rows).cpu().numpy()
    titles = [t if i == 0 else "" for t in ["original", "pixel-permuted", "8x8 shuffled", "4x4 shuffled"] for i in range(8)]
    image_grid(imgs, titles, Q, "q2_transform_examples", ncols=8, suptitle="Rows: original | pixel permutation | 8x8 blocks | 4x4 blocks")

if __name__ == "__main__": main()
