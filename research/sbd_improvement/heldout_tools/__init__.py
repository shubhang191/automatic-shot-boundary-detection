"""Annotation and sealed-evaluation tools for the independent held-out set.

These tools only read label files, prediction files and model files. None of them runs a detector or a verifier, so they
can be used while the labels are still being prepared without exposing the new videos to any model."""
