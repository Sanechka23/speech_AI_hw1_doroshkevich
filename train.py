import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from torchaudio.datasets import SPEECHCOMMANDS
from melbanks import LogMelFilterBanks

class BinarySpeechCommands(Dataset):
    def __init__(self, subset="training"):
        self.dataset = SPEECHCOMMANDS('./data', download=False, subset=subset)
        self.data = []
        print(f"Filtering {subset} dataset for YES/NO classes...")
        for i in range(len(self.dataset)):
            try:
                item = self.dataset[i]
                label = item[2]
                if label in ["yes", "no"]:
                    self.data.append(item)
            except Exception:
                continue
        print(f"Finished loading {subset}. Total YES/NO samples: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        waveform, sample_rate, label, speaker_id, utterance_number = self.data[idx]
        if waveform.shape[1] < 16000:
            pad = 16000 - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad))
        elif waveform.shape[1] > 16000:
            waveform = waveform[:, :16000]
        target = 1.0 if label == "yes" else 0.0
        return waveform, torch.tensor([target], dtype=torch.float32)

class SpeechDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=128):
        super().__init__()
        self.batch_size = batch_size

    def setup(self, stage=None):
        self.train_dataset = BinarySpeechCommands(subset="training")
        self.val_dataset = BinarySpeechCommands(subset="validation")
        self.test_dataset = BinarySpeechCommands(subset="testing")

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)


class SpeechCommandModel(pl.LightningModule):
    def __init__(self, n_mels=80, groups=1):
        super().__init__()
        self.save_hyperparameters()
        self.feature_extractor = LogMelFilterBanks(
            n_mels=n_mels, samplerate=16000, n_fft=400, hop_length=160
        )

        self.conv1 = nn.Conv1d(n_mels, 32, kernel_size=3, padding=1, groups=groups)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1, groups=groups)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1, groups=groups)
        self.bn3 = nn.BatchNorm1d(128)

        self.pool = nn.MaxPool1d(2)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 1)
        self.train_epoch_start_time = 0.0

    def forward(self, x):
        x = x.squeeze(1)
        with torch.no_grad():
            x = self.feature_extractor(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.adaptive_pool(x)
        x = x.squeeze(-1)
        x = self.fc(x)
        return x

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        preds = torch.sigmoid(logits) >= 0.5
        acc = (preds == y).float().mean()
        self.log('val_acc', acc, prog_bar=True)
        return acc

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        preds = torch.sigmoid(logits) >= 0.5
        acc = (preds == y).float().mean()
        self.log('test_acc', acc, prog_bar=True)
        return acc

    def on_train_epoch_start(self):
        self.train_epoch_start_time = time.time()

    def on_train_epoch_end(self):
        elapsed = time.time() - self.train_epoch_start_time
        self.log('epoch_time', elapsed, prog_bar=True)

if __name__ == '__main__':
    from thop import profile

    model = SpeechCommandModel()
    x = torch.randn(1, 1, 16000)
    macs, params = profile(model, inputs=(x,), verbose=False)
    flops = macs * 2

    print("-" * 40)
    print(f"Параметры: {params:,.0f}")
    print(f"FLOPs: {flops:,.0f}")
    print("-" * 40)

    if params > 100_000:
        print("Модель больше 100К параметров!")
    else:
        print("Модель меньше 100К параметров.")

    dm = SpeechDataModule(batch_size=128)
    trainer = pl.Trainer(max_epochs=5, accelerator="auto", devices=1, log_every_n_steps=10)
    trainer.fit(model, datamodule=dm)
    trainer.test(model, datamodule=dm)
