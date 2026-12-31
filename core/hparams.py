"""Fixed table of per-model generation hyperparameters — nothing outside these values is used.

Why this is needed
------------------
The generation batch size (RTF's gen_batch, the skeleton-forcing loop's chunk) was
previously set ad hoc via command line and environment variables, and was never
recorded in provenance. As a result there was no way to tell after the fact which
batch produced a given artifact on disk. A value differing across seeds would have
gone unnoticed.

This file pins that value to a single choice per (model, dataset). Adapters read the
value only from here and record it verbatim in provenance. All seeds in the same cell
are produced with the same value.

Does batch size affect the result?
----------------------------------
Checking the RTF repo, gen_batch is only the DataLoader's batch_size
(repo/src/realtabformer/rtf_sampler.py:1010); each entity is generated independently,
conditioned only on its own parent row. There is no reject-and-resample step, and
parent rows have a fixed column count so there is no padding within a batch.
Therefore it has no effect on the distribution.

Where it does matter is the order of random-number consumption. With the same seed, a
different batch consumes randomness in a different order and produces different
samples. So batch size is not "a value that changes the result" but "a value needed
for reproduction." Hence we record and fix it.

How the values were chosen
--------------------------
GPU is an RTX A5000, 24.5GB. Measured peak usage:
  RTF useg chunk 8  — sparkov 23.7GB (right at the edge), online_retail 8.5GB
  RTF useg chunk 4  — berka 18.4GB, sparkov 11.9GB
  RTF sreal batch 16 — online_retail finished in 22 min
We use a value that is safe on the heaviest dataset, shared across all datasets. Using
a different value per dataset would require justifying "why is this cell different?"
every time, and opens the door to values silently diverging across seeds.
"""
from __future__ import annotations

# Generation-stage values. (model -> item). Shared across datasets until a measured
# reason to split per dataset arises.
GEN = {
    "rtf": {
        # published (sreal/base): number of entities loaded onto the GPU at once
        "gen_batch": 16,
        # skeleton (useg/selftime): entity chunk size for the skeleton-forcing loop
        "useg_chunk": 4,
    },
}

# Training-stage values — a record of which values already-trained models were built
# with. Changing these requires retraining.
TRAIN = {
    # These values are not guesses; they were read directly from the saved model config
    # (models/{ds}/rtf/child|parent/id*/rtf_config.json). Several items differ from the
    # code defaults, and at the time they were passed via the RTF_OMAX/RTF_BS/RTF_CKPT
    # environment variables and recorded nowhere. Following the code defaults when
    # retraining silently produces a different model whose relational_max_length shrinks
    # from 11,043 to 509.
    "rtf": {
        "epochs": 50,
        "parent_batch_size": 64,
        # Child-model batch is 1 with gradient accumulation 4. Sequences exceed 10k
        # tokens, so it cannot be set larger than this.
        "child_batch_size": 1,
        "gradient_accumulation_steps": 4,
        # Gradient checkpointing — recomputes activations to cut attention memory.
        # Required at the sequence length above.
        "gradient_checkpointing": True,
        # Training sequence-length filter. None = off.
        # Left at the code default of 512, sparkov has 0% of entities under 512 so the
        # training data is entirely empty and it dies (ValueError: Column 'length'
        # doesn't exist), while coupon/online_retail do not die but train silently with
        # relational_max_length shrunk to 509 — the latter is more dangerous.
        "output_max_length": None,
        "num_bootstrap": 10,
        # Decimal places RTF uses when writing numbers as tokens (default at
        # realtabformer.py:106). t_offset is in units of 'days', so 4 places means an
        # 8.64-second grid. That is, RTF cannot represent second resolution in either
        # training or generation. berka's contract is in integer days so this has no
        # effect (0 snaps), while the second-resolution coupon/sparkov/online_retail
        # have their skeleton times pulled onto this grid (measured coupon: max 4.32s,
        # mean 2.16s, 0 over 10s). This is the published default, so we do not change it.
        "numeric_precision": 4,
    },
}


def gen(model: str) -> dict:
    """Generation hyperparameters. Unregistered models fail immediately rather than
    silently falling back to defaults."""
    if model not in GEN:
        raise KeyError(f"hparams.GEN has no '{model}' entry — register the value first")
    return dict(GEN[model])


def train(model: str) -> dict:
    if model not in TRAIN:
        raise KeyError(f"hparams.TRAIN has no '{model}' entry — register the value first")
    return dict(TRAIN[model])
