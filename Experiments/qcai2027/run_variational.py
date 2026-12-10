"""Block 'variational' of the experiment (plan section 19, FW2): runs its steps in order (see qc_pipeline.py and --list).

    python Experiments/qcai2027/run_variational.py [--device cuda|cpu] [--list] [--from N] [--to N] [--dry-run]
"""
import sys

from qc_pipeline import run_block

if __name__ == "__main__":
    sys.exit(run_block("variational"))
