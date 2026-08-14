"""HyperMem experiment-orchestration package (Hydra-driven pipeline runner).

Additive to the existing hypermem/main/stageN_*.py scripts and hypermem/main/eval.py — this
package never imports or modifies stage scripts; it shells out to them via subprocess.
"""
