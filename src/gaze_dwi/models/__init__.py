"""The two model families, both validated leave-one-subject-out.

``lightgbm_loso`` fits gradient-boosted trees to the 83 engineered features and
returns attribution alongside the score. ``rocket_loso`` fits the Random
Convolutional Kernel Transform to the raw four-channel waveform and returns only
a score, which is the trade being measured: ten thousand random kernels have no
interpretable per-feature attribution to give.

Both hold out one subject at a time. A driver monitoring system meets drivers it
was not trained on, so a split that let the same person appear on both sides
would report a number no deployment could reproduce.
"""
