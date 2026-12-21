"""sbdlab: isolated research code for auditing and improving the shot boundary detectors.

Nothing in this package is imported by the application (src/sbd_app) and nothing here
modifies detector weights, fitted bundles, C++ models, manifests or expected outputs.
Data (SHOT200 ground truth, cached frames, detector outputs) is read from a directory
given by the SBD_RESEARCH_DATA environment variable and is never written back.
"""
