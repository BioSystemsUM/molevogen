import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plotTraining(dicTrain, dicEvals={}, epoch=None):
    sns.set_theme(style="whitegrid")
    nrows = 2
    # Check if any epoch has reconstruction or sampling eval data
    has_recon = any(
        isinstance(dicEvals.get(k), dict) and dicEvals[k].get("reconstruction_eval") is not None
        for k in dicEvals
    )
    has_sampling = any(
        isinstance(dicEvals.get(k), dict) and dicEvals[k].get("sampling_eval") is not None
        for k in dicEvals
    )
    if len(dicEvals) >= 2:
        if has_recon:
            nrows += 1
        if has_sampling:
            nrows += 1

    fig, axe = plt.subplots(nrows=nrows, ncols=1, figsize=(20, 15))
    colors = sns.color_palette("colorblind")

    for i, title in enumerate(["training_loss", "validation_loss"]):
        for j, loss in enumerate(dicTrain[title].keys()):
            axe[i].plot(
                dicTrain[title][loss],
                linestyle="-",
                zorder=3,
                lw=2,
                label=loss,
                color=colors[j % len(colors)],
            )

        if title == "validation_loss":
            total_val_loss = dicTrain[title].get("total", [])
            if total_val_loss:
                best_epoch = np.argmin(total_val_loss)
                best_loss = total_val_loss[best_epoch]

                # Just add a marker point and legend entry
                axe[i].plot(
                    best_epoch,
                    best_loss,
                    "r*",
                    markersize=15,
                    label=f"Best Validation Loss (Epoch {best_epoch + 1})",
                )

        axe[i].set_title(f"{title.split('_')[0].capitalize()} Losses Over Epochs", fontsize=20)
        axe[i].set_xticks([0] + list(range(9, len(dicEvals.keys()), 10)))

        axe[i].set_xticklabels(
            ["1"] + [str(x) for x in dicEvals.keys() if (x % 10) == 0], fontsize=18
        )
        axe[i].tick_params(axis="y", labelsize=18)

        axe[i].set_xlabel("Epochs", fontsize=18)
        axe[i].set_ylabel("Loss", fontsize=18)

        axe[i].legend(fontsize=18)

        axe[i].grid(True, linestyle="--", alpha=0.6)

    if len(dicEvals) >= 2:
        # Use all epochs if few, otherwise thin to every 10th
        all_eval_keys = sorted(dicEvals.keys())
        if len(all_eval_keys) > 20:
            all_eval_keys = [x for x in all_eval_keys if (x % 10) == 0]

        # Filter to epochs that have reconstruction data
        recon_keys = [
            x for x in all_eval_keys if dicEvals[x].get("reconstruction_eval") is not None
        ]
        # Filter to epochs that have sampling data
        sample_keys = [x for x in all_eval_keys if dicEvals[x].get("sampling_eval") is not None]

        if recon_keys:
            recon_labels = [str(x) for x in recon_keys]
            axe[2].set_title("Reconstruction", fontsize=20)
            resconstruction = np.array([dicEvals[x]["reconstruction_eval"] for x in recon_keys])
            axe[2].plot(resconstruction[:, 1], linestyle="-", zorder=3, lw=2, label="valid")
            axe[2].plot(resconstruction[:, 0], linestyle="--", zorder=3, lw=2, label="recon")
            axe[2].set_xticks(range(len(recon_keys)))
            axe[2].set_xticklabels(recon_labels, fontsize=18)
            axe[2].tick_params(axis="y", labelsize=18)

            axe[2].set_xlabel("Epochs", fontsize=18)
            axe[2].set_ylabel("%", fontsize=18)
            axe[2].set_ylim(0, 100)  # Set y-axis limits

            axe[2].legend(fontsize=18)
            axe[2].grid(True, linestyle="--", alpha=0.6)

        if sample_keys:
            sample_labels = [str(x) for x in sample_keys]
            axe[-1].set_title("Generation", fontsize=20)
            generation = np.array(
                [list(dicEvals[x]["sampling_eval"].values()) for x in sample_keys], dtype=float
            )
            axe[-1].plot(generation[:, 0], "-", zorder=3, lw=2, label="valid")
            axe[-1].plot(generation[:, 1], "-", zorder=3, lw=2, label="duplicates")
            axe[-1].set_xticks(range(len(sample_keys)))
            axe[-1].set_xticklabels(sample_labels)
            axe[-1].tick_params(axis="y", labelsize=18)
            axe[-1].set_ylim(0, 100)  # Set y-axis limits
            axe[-1].set_ylabel("%", fontsize=18)
            axe[-1].legend(fontsize=18)
            axe[-1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()


def plotTrainVsVal(dicTrain):
    """Overlay total training loss vs total validation loss on one chart."""
    sns.set_theme(style="whitegrid")
    colors = sns.color_palette("colorblind")

    train_total = dicTrain.get("training_loss", {}).get("total", [])
    val_total = dicTrain.get("validation_loss", {}).get("total", [])

    if not train_total and not val_total:
        print("No total loss data available")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    epochs = range(1, max(len(train_total), len(val_total)) + 1)

    if train_total:
        ax.plot(
            epochs[: len(train_total)],
            train_total,
            "-",
            lw=2,
            color=colors[0],
            label="Training Loss",
        )
    if val_total:
        ax.plot(
            epochs[: len(val_total)], val_total, "-", lw=2, color=colors[1], label="Validation Loss"
        )

        best_epoch = int(np.argmin(val_total))
        ax.plot(
            best_epoch + 1,
            val_total[best_epoch],
            "r*",
            markersize=15,
            label=f"Best Val Loss (Epoch {best_epoch + 1})",
        )

    ax.set_title("Training vs Validation Loss (Total)", fontsize=16)
    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("Loss", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


def plotTraining_comparison(dicTrain1, dicEvals1={}, dicTrain2=None, dicEvals2={}, epoch=None):

    sns.set_theme(style="whitegrid")
    nrows = 2
    if len(dicEvals1) >= 20:
        if "reconstruction_eval" in dicEvals1[10]:
            nrows += 1
        if "sampling_eval" in dicEvals1[10]:
            nrows += 1

    fig, axe = plt.subplots(nrows=nrows, ncols=1, figsize=(20, 15))
    colors1 = sns.color_palette("colorblind")
    colors2 = sns.color_palette("dark")

    # Plot training and validation losses for both models
    for i, title in enumerate(["training_loss", "validation_loss"]):
        # initialize best-epoch trackers so lint/type checkers know they exist
        best_epoch_canon = None
        best_epoch_standard = None
        # Canon
        for j, loss in enumerate(dicTrain1[title].keys()):
            if loss == "total":
                axe[i].plot(
                    dicTrain1[title][loss],
                    linestyle="-",
                    zorder=3,
                    lw=3,
                    label=f"Canon: {loss}",
                    color=colors1[j % len(colors1)],
                )

                if title == "validation_loss":
                    best_epoch_canon = np.argmin(dicTrain1[title][loss])
                    loss_best_epoch = dicTrain1[title][loss][best_epoch_canon]
                    axe[i].axvline(
                        x=best_epoch_canon + 1,
                        linewidth=10,
                        label="Best loss canon: {:.4f}".format(loss_best_epoch),
                        color=colors1[j % len(colors1)],
                    )

        title_flag = None
        # Standard
        if dicTrain2:
            for j, loss in enumerate(dicTrain2[title].keys()):
                if loss == "total":
                    axe[i].plot(
                        dicTrain2[title][loss],
                        linestyle="--",
                        zorder=3,
                        lw=3,
                        label=f"Standard: {loss}",
                        color=colors2[j % len(colors2)],
                    )

                    if title == "validation_loss":
                        title_flag = "validation_loss"
                        best_epoch_standard = np.argmin(dicTrain2[title][loss])
                        loss_best_epoch = dicTrain2[title][loss][best_epoch_standard]
                        axe[i].axvline(
                            x=best_epoch_standard + 1,
                            linewidth=10,
                            label="Best loss standard: {:.4f}".format(loss_best_epoch),
                            color=colors2[j % len(colors2)],
                        )

        if epoch is not None:
            axe[i].axvline(x=epoch - 1, alpha=0.5, linewidth=10, label="Chosen Epoch")

        axe[i].set_title(f"{title.split('_')[0].capitalize()} Losses Over Epochs", fontsize=20)
        axe[i].set_xticks([0] + list(range(9, len(dicEvals1.keys()), 10)))
        axe[i].set_xticklabels(
            ["1"] + [str(x) for x in dicEvals1.keys() if (x % 10) == 0], fontsize=18
        )

        if title_flag == "validation_loss":
            # Set the xticks for the plot
            # Only append best-epoch markers if we computed them
            xticks = [0] + list(range(9, len(dicEvals1.keys()), 10))
            if best_epoch_canon is not None:
                xticks.append(int(best_epoch_canon + 1))
            if best_epoch_standard is not None:
                xticks.append(int(best_epoch_standard + 1))
            axe[i].set_xticks(xticks)

            # Set xticklabels with the best epochs highlighted
            xticklabels = ["1"] + [str(x) for x in dicEvals1.keys() if (x % 10) == 0]
            if best_epoch_canon is not None:
                xticklabels.append(f"{best_epoch_canon + 1}")
            if best_epoch_standard is not None:
                xticklabels.append(f"{best_epoch_standard + 1}")
            axe[i].set_xticklabels(xticklabels, fontsize=18)

            for label in axe[i].get_xticklabels():
                if (best_epoch_canon is not None and label.get_text() == str(best_epoch_canon + 1)) or (best_epoch_standard is not None and label.get_text() == str(best_epoch_standard + 1)):
                    label.set_fontweight("bold")
                    # You can change the color if you'd like
                    label.set_color("red")

                    # Add a background color to the label
                    label.set_bbox(
                        dict(facecolor="yellow", edgecolor="none", boxstyle="round,pad=0.3")
                    )

        axe[i].tick_params(axis="y", labelsize=18)
        axe[i].set_xlabel("Epochs", fontsize=18)
        axe[i].set_ylabel("Loss", fontsize=18)
        axe[i].legend(fontsize=18)
        axe[i].grid(True, linestyle="--", alpha=0.6)

    # Plot reconstruction and sampling evaluations
    if len(dicEvals1) >= 20:
        if "reconstruction_eval" in dicEvals1[10]:
            axe[2].set_title("Reconstruction", fontsize=20)
            # Canon
            resconstruction1 = np.array(
                [dicEvals1[x]["reconstruction_eval"] for x in dicEvals1.keys() if (x % 10) == 0]
            )
            axe[2].plot(resconstruction1[:, 1], linestyle="-", zorder=3, lw=3, label="Canon: valid")
            axe[2].plot(resconstruction1[:, 0], linestyle="-", zorder=3, lw=3, label="Canon: recon")

            # Standard
            if dicEvals2:
                resconstruction2 = np.array(
                    [dicEvals2[x]["reconstruction_eval"] for x in dicEvals2.keys() if (x % 10) == 0]
                )
                axe[2].plot(
                    resconstruction2[:, 1],
                    linestyle="--",
                    zorder=3,
                    lw=3,
                    label="Standard: valid",
                    color=colors2[0],
                )
                axe[2].plot(
                    resconstruction2[:, 0],
                    linestyle="--",
                    zorder=3,
                    lw=3,
                    label="Standard: recon",
                    color=colors2[1],
                )

            axe[2].set_xticks(range(len(dicEvals1.keys()) // 10))
            axe[2].set_xticklabels([str(x) for x in dicEvals1.keys() if (x % 10) == 0], fontsize=18)
            axe[2].tick_params(axis="y", labelsize=18)
            axe[2].set_xlabel("Epochs", fontsize=18)
            axe[2].set_ylabel("%", fontsize=18)
            axe[2].set_ylim(0, 100)
            axe[2].legend(fontsize=18)
            axe[2].grid(True, linestyle="--", alpha=0.6)

        if "sampling_eval" in dicEvals1[10]:
            axe[-1].set_title("Generation", fontsize=20)
            # Canon
            generation1 = np.array(
                [
                    list(dicEvals1[x]["sampling_eval"].values())
                    for x in dicEvals1.keys()
                    if (x % 10) == 0
                ],
                dtype=float,
            )
            axe[-1].plot(generation1[:, 0], "-", zorder=3, lw=3, label="Canon: valid")
            axe[-1].plot(generation1[:, 1], "-", zorder=3, lw=3, label="Canon: duplicates")

            # Standard
            if dicEvals2:
                generation2 = np.array(
                    [
                        list(dicEvals2[x]["sampling_eval"].values())
                        for x in dicEvals2.keys()
                        if (x % 10) == 0
                    ],
                    dtype=float,
                )
                axe[-1].plot(
                    generation2[:, 0],
                    "--",
                    zorder=3,
                    lw=3,
                    label="Standard: valid",
                    color=colors2[0],
                )
                axe[-1].plot(
                    generation2[:, 1],
                    "--",
                    zorder=3,
                    lw=3,
                    label="Standard: duplicates",
                    color=colors2[1],
                )

            axe[-1].set_xticks(range(len(dicEvals1.keys()) // 10))
            axe[-1].set_xticklabels([str(x) for x in dicEvals1.keys() if (x % 10) == 0])
            axe[-1].tick_params(axis="y", labelsize=18)
            axe[-1].set_ylim(0, 100)
            axe[-1].set_ylabel("%", fontsize=18)
            axe[-1].legend(fontsize=18)
            axe[-1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()


def plotSmoothness(dicEvals):

    try:
        if not any("smoothness_eval" in a for dic in dicEvals.values() for a in dic.keys()):
            return
    except AttributeError:
        return

    smoothness = list(
        filter(None.__ne__, [dicEvals[x]["smoothness_eval"] for x in dicEvals.keys()])
    )

    if len(smoothness) == 0:
        return

    fig, axe = plt.subplots(nrows=1, ncols=2, figsize=(20, 5))

    axe[0].set_title("Reconstructed valid SMILES, increasing distance")
    axe[1].set_title("Generated valid SMILES, increasing distance")

    for i in range(2):
        axe[i].plot(list(smoothness[-1][i].values()), "-", zorder=3, lw=4)
        axe[i].set_xticks(range(len(smoothness[-1][i].keys())))
        axe[i].set_xticklabels(list(smoothness[-1][i].keys()))
        axe[i].grid(visible=True, axis="y", zorder=0, color="lavender")
        axe[i].set_ylabel("%", fontsize=16)
        axe[i].set_xlabel("Distance", fontsize=16)
        axe[i].spines["top"].set_visible(False)
        axe[i].spines["right"].set_visible(False)
        axe[i].spines["bottom"].set_visible(False)
        axe[i].spines["left"].set_visible(False)


def plotFineTune(dicEvals):

    metrics = {k: [] for k in dicEvals[1]["finetuning_eval"].keys()}
    for i in range(1, len(dicEvals) + 1):
        for k in dicEvals[i]["finetuning_eval"].keys():
            metrics[k].append(float(dicEvals[i]["finetuning_eval"][k]))

    fig, axe = plt.subplots(nrows=1, ncols=2, figsize=(18, 6))
    for k in dicEvals[1]["finetuning_eval"].keys():
        if k == "valid":
            axe[0].plot(metrics[k], "-", zorder=3, lw=3, label=str(k))
        else:
            axe[1].plot(metrics[k], "-", zorder=3, lw=3, label=str(k))

    if "sweetness_eval" in dicEvals[1].keys():
        # The metric only runs every epochTrigger epochs; other epochs hold None
        epochs, media = [], []
        for i in range(1, len(dicEvals) + 1):
            scores = dicEvals[i].get("sweetness_eval")
            if scores is None:
                continue
            scores = np.asarray(scores, dtype=float) * 100
            valid = scores[scores != 0]  # only consider valid mols
            epochs.append(i - 1)  # x axis is 0-based, labelled as epoch + 1
            media.append(valid.mean() if valid.size else np.nan)
        if epochs:
            axe[0].plot(epochs, media, "-o", zorder=3, lw=3, label="sweeteners")
    n_epochs = len(metrics["valid"])
    # Choose tick spacing to avoid crowding: ~10-15 ticks max
    if n_epochs <= 20:
        tick_step = 1
    elif n_epochs <= 50:
        tick_step = 5
    else:
        tick_step = 10

    for i in [0, 1]:
        axe[i].grid(visible=True, axis="y", zorder=0, color="lavender")
        axe[i].legend()
        axe[i].set_ylabel("%")
        axe[i].set_xlabel("Epoch")
        tick_positions = list(range(0, n_epochs, tick_step))
        tick_labels = [str(x + 1) for x in tick_positions]
        axe[i].set_xticks(tick_positions)
        axe[i].set_xticklabels(tick_labels)
        axe[i].spines["top"].set_visible(False)
        axe[i].spines["right"].set_visible(False)
        axe[i].spines["bottom"].set_visible(False)
        axe[i].spines["left"].set_visible(False)

    plt.show()


def plot_training_curves_enhanced(results_dict, save_path=None):
    """
    Plot training loss curves with enhanced styling

    Args:
        results_dict: Dictionary containing training results
        save_path: Path to save the plot

    Returns:
        matplotlib.figure.Figure: The created figure
    """
    if "dicTrain" not in results_dict:
        print("No training data available for plotting")
        return None

    train_data = results_dict["dicTrain"]

    # Determine number of subplots needed
    available_metrics = [
        key
        for key in ["loss", "reconstruction_loss", "kl_loss"]
        if key in train_data and train_data[key]
    ]

    if not available_metrics:
        print("No training metrics available for plotting")
        return None

    n_plots = len(available_metrics)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    fig.suptitle("Training Progress", fontsize=16, fontweight="bold")

    colors = ["blue", "green", "red", "purple", "orange"]

    for i, metric in enumerate(available_metrics):
        epochs = list(range(len(train_data[metric])))
        axes[i].plot(
            epochs, train_data[metric], color=colors[i % len(colors)], linewidth=2, alpha=0.8
        )
        axes[i].set_title(f"{metric.replace('_', ' ').title()}", fontweight="bold")
        axes[i].set_xlabel("Epoch")
        axes[i].set_ylabel("Loss")
        axes[i].grid(True, alpha=0.3)

        # Add final value annotation
        final_value = train_data[metric][-1]
        axes[i].annotate(
            f"Final: {final_value:.4f}",
            xy=(epochs[-1], final_value),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
            fontsize=10,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Training curves saved to: {save_path}")

    return fig
