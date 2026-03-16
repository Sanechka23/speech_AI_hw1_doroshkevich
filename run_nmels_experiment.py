import os
import pandas as pd
import matplotlib.pyplot as plt
import pytorch_lightning as pl
from train import SpeechDataModule, SpeechCommandModel
from pytorch_lightning.loggers import CSVLogger

def find_metrics_csv(log_dir):
    if not os.path.exists(log_dir):
        return ""
    path = os.path.join(log_dir, "metrics.csv")
    if os.path.exists(path):
        return path
    versions = [d for d in os.listdir(log_dir) if d.startswith('version_')]
    if versions:
        latest = sorted(versions, key=lambda v: int(v.split('_')[1]))[-1]
        return os.path.join(log_dir, latest, "metrics.csv")
    return ""

def run_experiment():
    n_mels_values = [20, 40, 80]
    results = []
    dm = SpeechDataModule(batch_size=128)
    history_dfs = {}

    for n in n_mels_values:
        print(f"\n{'='*50}\nn_mels = {n}\n{'='*50}")

        model = SpeechCommandModel(n_mels=n, groups=1)
        logger = CSVLogger("logs", name=f"n_mels_{n}")

        trainer = pl.Trainer(
            max_epochs=5, accelerator="auto", devices=1,
            logger=logger, log_every_n_steps=10
        )
        trainer.fit(model, datamodule=dm)

        test_res = trainer.test(model, datamodule=dm)
        test_acc = test_res[0].get('test_acc', 0.0) if test_res else 0.0
        results.append({'n_mels': n, 'test_acc': test_acc})

        metrics_file = find_metrics_csv(logger.log_dir)
        if metrics_file and os.path.exists(metrics_file):
            history_dfs[n] = pd.read_csv(metrics_file)

    for r in results:
        print(f"n_mels={r['n_mels']}, acc={r['test_acc']:.4f}")

    plt.figure(figsize=(10, 6))
    for n, df in history_dfs.items():
        if 'train_loss' in df.columns and 'step' in df.columns:
            train_df = df.dropna(subset=['train_loss'])
            plt.plot(train_df['step'], train_df['train_loss'], label=f'n_mels={n}', linewidth=2)
    plt.title('Training Loss vs Steps')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/n_mels_train_loss.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    labels = [str(r['n_mels']) for r in results]
    accs = [r['test_acc'] for r in results]
    bars = plt.bar(labels, accs, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.title('Test Accuracy vs n_mels')
    plt.xlabel('n_mels')
    plt.ylabel('Test Accuracy')
    plt.ylim(0, 1.05)
    for bar in bars:
        y = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, y + 0.01, f'{y:.4f}', ha='center', va='bottom', fontweight='bold')
    plt.savefig("plots/n_mels_test_accuracy.png")
    plt.close()

    print("Plots saved to plots/")

if __name__ == '__main__':
    run_experiment()
