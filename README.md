# Homework 1: Digital Signal Processing

Первое домашнее задание по курсу **Speech Recognition and Generation**.

## Structure

```
├── melbanks.py                  # LogMelFilterBanks layer
├── train.py                     # Dataset, DataModule, Model, training
├── test_mel.py                  # Verification vs torchaudio
├── run_nmels_experiment.py      # n_mels experiment (20, 40, 80)
├── run_groups_experiment.py     # groups experiment (1, 2, 4, 8, 16)
├── fur-seal.wav                 # Test seal audio for melbanks verification
├── plots/                       # Result plots
├── logs/                        # Training logs (CSVLogger)
└── data/                        # Google Speech Commands dataset
```


## Requirements

torch, torchaudio, pytorch_lightning, thop, pandas, matplotlib
