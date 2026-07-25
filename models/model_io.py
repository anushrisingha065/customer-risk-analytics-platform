"""
model_io.py

Utility functions for saving and loading models.
"""

from __future__ import annotations

import os

from .pygam_model import PyGAMModel


# ==========================================================
# SAVE
# ==========================================================

def save_model(
    model: PyGAMModel,
    path: str,
):

    directory = os.path.dirname(path)

    if directory:

        os.makedirs(directory, exist_ok=True)

    model.save(path)


# ==========================================================
# LOAD
# ==========================================================

def load_model(
    path: str,
):

    return PyGAMModel.load(path)