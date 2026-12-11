"""Locate repo pieces (eval/gates.py, inventory/en.tsv). Locally they sit in the repo root; on spark they are copied to critic/_repo/."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..") if os.path.exists(os.path.join(HERE, "..", "eval", "gates.py")) else os.path.join(HERE, "_repo")
REPO = os.path.abspath(REPO)
sys.path.insert(0, os.path.join(REPO, "eval"))
INV_TSV = os.path.join(REPO, "inventory", "en.tsv")
