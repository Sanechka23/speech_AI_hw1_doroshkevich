import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import pytorch_lightning as pl
from thop import profile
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
    groups_values = [1, 2, 4, 8, 16]
    results = []
    dm = SpeechDataModule(batch_size=128)
    history_dfs = {}

    for g in groups_values:
        print(f"\n{'='*50}\ngroups = {g}\n{'='*50}")

        model = SpeechCommandModel(n_mels=80, groups=g)

        x = torch.randn(1, 1, 16000)
        macs, params = profile(model, inputs=(x,), verbose=False)
        flops = macs * 2
        print(f"Params: {params:,.0f}, FLOPs: {flops:,.0f}")

        logger = CSVLogger("logs", name=f"groups_{g}")
        trainer = pl.Trainer(
            max_epochs=5, accelerator="auto", devices=1,
            logger=logger, log_every_n_steps=10
        )
        trainer.fit(model, datamodule=dm)

        test_res = trainer.test(model, datamodule=dm)
        test_acc = test_res[0].get('test_acc', 0.0) if test_res else 0.0

        metrics_file = find_metrics_csv(logger.log_dir)
        avg_epoch_time = 0.0
        if metrics_file and os.path.exists(metrics_file):
            df = pd.read_csv(metrics_file)
            history_dfs[g] = df
            if 'epoch_time' in df.columns:
                avg_epoch_time = df['epoch_time'].dropna().mean()

        results.append({
            'groups': g, 'test_acc': test_acc,
            'params': params, 'flops': flops,
            'avg_epoch_time': avg_epoch_time
        })

    for r in results:
        print(f"groups={r['groups']}, acc={r['test_acc']:.4f}, params={r['params']}, flops={r['flops']}, time={r['avg_epoch_time']:.2f}s")

    labels = [str(r['groups']) for r in results]

    plt.figure(figsize=(8, 5))
    accs = [r['test_acc'] for r in results]
    bars = plt.bar(labels, accs, color='#1f77b4')
    plt.title('Test Accuracy vs groups')
    plt.xlabel('groups')
    plt.ylabel('Test Accuracy')
    plt.ylim(0, 1.05)
    for bar in bars:
        y = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, y + 0.01, f'{y:.4f}', ha='center', va='bottom', fontweight='bold')
    plt.savefig("plots/groups_test_accuracy.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    times = [r['avg_epoch_time'] for r in results]
    plt.plot(labels, times, marker='o', color='#ff7f0e', linewidth=2)
    plt.title('Avg Epoch Time vs groups')
    plt.xlabel('groups')
    plt.ylabel('Time (s)')
    plt.grid(True)
    plt.savefig("plots/groups_epoch_time.png")
    plt.close()

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.set_xlabel('groups')
    ax1.set_ylabel('Parameters', color='tab:red')
    ax1.plot(labels, [r['params'] for r in results], marker='s', color='tab:red', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax2 = ax1.twinx()
    ax2.set_ylabel('FLOPs', color='tab:blue')
    ax2.plot(labels, [r['flops'] for r in results], marker='^', color='tab:blue', linewidth=2)
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    fig.tight_layout()
    plt.title('Params & FLOPs vs groups')
    plt.savefig("plots/groups_complexity.png")
    plt.close()

    print("Plots saved to plots/")

if __name__ == '__main__':
    run_experiment()
