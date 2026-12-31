#!/usr/bin/env python3
"""学習済みの重み（679MB）と、TUM RGB-Dの2つの動画（約1.8GB）を取得する。"""

from src.dataset import SEQUENCES, download_sequence
from src.model import download_weights

if __name__ == "__main__":
    for model in ("DA3-SMALL", "DA3-BASE"):
        print(download_weights(model))
    for sequence in SEQUENCES:
        print(download_sequence(sequence))
