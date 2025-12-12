import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

LOG_FILE = "train.log"

def extract_epoch_losses(path):
    text = Path(path).read_text(errors="replace")

    epoch_splits = re.split(r"Epoch\s+(\d+)", text)

    epoch_losses = {}

    for i in range(1, len(epoch_splits), 2):
        epoch_num = int(epoch_splits[i])
        epoch_text = epoch_splits[i+1]

        losses = re.findall(r"(?i)loss[^0-9]*([0-9]*\.?[0-9]+)", epoch_text)
        losses = [float(x) for x in losses]

        if len(losses) > 0:
            epoch_losses[epoch_num] = np.mean(losses)

    return epoch_losses


def plot_epoch_loss(epoch_losses):
    epochs = sorted(epoch_losses.keys())
    losses = [epoch_losses[e] for e in epochs]

    plt.figure(figsize=(8,5))
    plt.plot(epochs, losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.title("Epoch vs Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("epoch_loss.png", dpi=150)
    plt.close()

def main():
    epoch_losses = extract_epoch_losses(LOG_FILE)

    if not epoch_losses:
        print("Could not find epoch-wise structure in log.")
        return

    print("Epoch Losses:", epoch_losses)
    plot_epoch_loss(epoch_losses)
    print("Saved epoch_loss.png")

if __name__ == "__main__":
    main()
