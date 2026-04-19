"""
entropy.py — Shannon-entropy profiling and HVR (Hypervariable Region) detection.

Workflow
--------
1. Load a per-type amino-acid alignment.
2. Compute per-column Shannon entropy (H), ignoring gap-only columns.
3. Apply a sliding-window smooth.
4. Call HVRs as contiguous runs of high-entropy columns (above threshold).
5. Compute per-HVR summaries and per-sequence features vs. prototype.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from Bio import AlignIO
from Bio.Align import AlignInfo, MultipleSeqAlignment

from src.utils import get_logger

logger = get_logger(__name__)

_GLY_MOTIF = re.compile(r"N[^P][ST]")   # N-linked glycosylation: N-X-[ST], X ≠ P


# ---------------------------------------------------------------------------
# Entropy helpers
# ---------------------------------------------------------------------------

def column_entropy(column: Sequence[str]) -> float:
    """
    Shannon entropy (bits, base-2) for one alignment column.

    Gap characters ``'-'`` are excluded from the frequency count.
    Returns 0.0 for all-gap columns.
    """
    residues = [c for c in column if c != "-"]
    if not residues:
        return 0.0
    counts  = Counter(residues)
    total   = len(residues)
    probs   = [v / total for v in counts.values()]
    return float(-sum(p * np.log2(p) for p in probs if p > 0))


def compute_entropy_profile(aln: MultipleSeqAlignment) -> np.ndarray:
    """
    Compute per-column Shannon entropy for an alignment.

    Returns a 1-D float array of length ``aln.get_alignment_length()``.
    """
    n_cols = aln.get_alignment_length()
    entropy = np.zeros(n_cols, dtype=float)
    for col_idx in range(n_cols):
        col = [str(aln[row_idx].seq[col_idx]) for row_idx in range(len(aln))]
        entropy[col_idx] = column_entropy(col)
    return entropy


def smooth_entropy(entropy: np.ndarray, window: int = 7) -> np.ndarray:
    """Apply a uniform sliding-window average to an entropy array."""
    if window <= 1:
        return entropy.copy()
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(entropy, kernel, mode="same")


# ---------------------------------------------------------------------------
# HVR detection
# ---------------------------------------------------------------------------

def call_hvrs(
    entropy:    np.ndarray,
    threshold:  float = 0.3,
    min_length: int   = 5,
    merge_gap:  int   = 3,
) -> pd.DataFrame:
    """
    Identify Hypervariable Regions from a per-column entropy array.

    Parameters
    ----------
    entropy    : 1-D array of per-column Shannon entropy values.
    threshold  : Entropy threshold above which a column is "variable".
    min_length : Minimum number of consecutive variable columns to form an HVR.
    merge_gap  : Merge HVR windows separated by ≤ this many conserved columns.

    Returns
    -------
    DataFrame with columns ``[HVR, aln_start, aln_end, length, mean_entropy]``
    (1-based alignment positions).
    """
    is_variable = (entropy >= threshold).astype(int)

    # ── find raw variable runs ────────────────────────────────────────────
    runs: list[tuple[int, int]] = []
    in_run = False
    start  = 0
    for i, v in enumerate(is_variable):
        if v and not in_run:
            start = i
            in_run = True
        elif not v and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, len(is_variable) - 1))

    # ── merge nearby runs ─────────────────────────────────────────────────
    if runs and merge_gap > 0:
        merged: list[tuple[int, int]] = [runs[0]]
        for s, e in runs[1:]:
            if s - merged[-1][1] - 1 <= merge_gap:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        runs = merged

    # ── filter by minimum length ──────────────────────────────────────────
    runs = [(s, e) for s, e in runs if (e - s + 1) >= min_length]

    records: list[dict] = []
    for i, (s, e) in enumerate(runs, start=1):
        records.append({
            "HVR":          f"HVR{i}",
            "aln_start":    s + 1,          # convert to 1-based
            "aln_end":      e + 1,
            "length":       e - s + 1,
            "mean_entropy": round(float(entropy[s : e + 1].mean()), 4),
        })

    hvr_df = pd.DataFrame(records)
    logger.info("Detected %d HVRs (threshold=%.2f, min_len=%d)", len(hvr_df), threshold, min_length)
    return hvr_df


# ---------------------------------------------------------------------------
# Sequence-level features vs. prototype
# ---------------------------------------------------------------------------

def _aa_identity(seq_a: str, seq_b: str) -> float:
    """Percent amino-acid identity, ignoring positions where either is a gap."""
    matches = sum(
        (a == b) and (a != "-")
        for a, b in zip(seq_a, seq_b)
    )
    valid = sum(
        (a != "-") or (b != "-")
        for a, b in zip(seq_a, seq_b)
    )
    return (100.0 * matches / valid) if valid else 0.0


def _majority_consensus(aln: MultipleSeqAlignment) -> str:
    """Gap-aware majority-rule consensus ('X' on ties, '-' for all-gap cols)."""
    n_cols = aln.get_alignment_length()
    cons: list[str] = []
    for i in range(n_cols):
        col = [str(rec.seq[i]) for rec in aln]
        non_gap = [c for c in col if c != "-"]
        if not non_gap:
            cons.append("-")
            continue
        top = Counter(non_gap).most_common(2)
        if len(top) > 1 and top[0][1] == top[1][1]:
            cons.append("X")
        else:
            cons.append(top[0][0])
    return "".join(cons)


def compute_hvr_features(
    aln:        MultipleSeqAlignment,
    hvr_df:     pd.DataFrame,
    adv_type:   str,
    seq_key:    pd.DataFrame | None = None,
    proto_id:   str | None          = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute per-sequence HVR features and per-HVR summaries.

    Parameters
    ----------
    aln       : Per-type amino-acid alignment.
    hvr_df    : HVR calls for this type (from ``call_hvrs``).
    adv_type  : Label (e.g., "HAdV-3").
    seq_key   : Optional metadata DataFrame with columns ``[id, type, year, country]``.
    proto_id  : Alignment record ID to use as prototype; auto-selected if None.

    Returns
    -------
    per_seq_df   : Per-sequence × per-HVR features.
    per_type_df  : Per-HVR summary statistics.
    """
    seq_map = {rec.id: str(rec.seq) for rec in aln}

    # ── select or build prototype ─────────────────────────────────────────
    if proto_id is None or proto_id not in seq_map:
        proto_id  = f"{adv_type}_CONSENSUS"
        proto_seq = _majority_consensus(aln)
        seq_map[proto_id] = proto_seq
        logger.debug("%s: using consensus as prototype", adv_type)
    else:
        proto_seq = seq_map[proto_id]
        logger.debug("%s: using prototype %s", adv_type, proto_id)

    # ── optional metadata lookup ──────────────────────────────────────────
    meta_lookup: dict[str, dict] = {}
    if seq_key is not None and not seq_key.empty:
        for _, row in seq_key.iterrows():
            meta_lookup[str(row["id"])] = row.to_dict()

    per_seq_rows: list[dict] = []

    for _, hvr_row in hvr_df.iterrows():
        s     = int(hvr_row["aln_start"]) - 1   # 0-based inclusive
        e     = int(hvr_row["aln_end"])  - 1
        hname = str(hvr_row["HVR"])
        pseg  = proto_seq[s : e + 1]

        for sid, full_seq in seq_map.items():
            qseg = full_seq[s : e + 1]
            ung  = qseg.replace("-", "")

            pct    = round(_aa_identity(qseg, pseg), 1)
            subs   = sum(
                (qa != pa) and (qa != "-") and (pa != "-")
                for qa, pa in zip(qseg, pseg)
            )
            gaps     = qseg.count("-")
            gly_pos  = [m.start() + 1 for m in _GLY_MOTIF.finditer(ung)]
            col_ents = [
                column_entropy([str(rec.seq[s + i]) for rec in aln])
                for i in range(e - s + 1)
            ]
            mean_h = round(float(np.mean(col_ents)), 4) if col_ents else 0.0

            row_data: dict = {
                "type":             adv_type,
                "HVR":              hname,
                "aln_start":        s + 1,
                "aln_end":          e + 1,
                "id":               sid,
                "is_prototype":     int(sid == proto_id),
                "len_aa":           len(ung),
                "pct_id_vs_proto":  pct,
                "substitutions":    subs,
                "gap_count":        gaps,
                "gly_count":        len(gly_pos),
                "gly_positions":    ";".join(map(str, gly_pos)) if gly_pos else "",
                "mean_entropy":     mean_h,
            }

            # ── attach optional metadata ──────────────────────────────────
            for col in ["year", "country", "host"]:
                row_data[col] = meta_lookup.get(sid, {}).get(col, "")

            per_seq_rows.append(row_data)

    per_seq_df = pd.DataFrame(per_seq_rows)

    # ── per-HVR summary ───────────────────────────────────────────────────
    if per_seq_df.empty:
        return per_seq_df, pd.DataFrame()

    per_type_df = (
        per_seq_df.groupby(["type", "HVR"])
        .agg(
            n_seq          = ("id",              "nunique"),
            median_len     = ("len_aa",          "median"),
            median_pct_id  = ("pct_id_vs_proto", "median"),
            iqr_pct_id     = ("pct_id_vs_proto", lambda x: round(x.quantile(0.75) - x.quantile(0.25), 1)),
            median_subs    = ("substitutions",   "median"),
            mean_entropy   = ("mean_entropy",    "mean"),
            pct_with_gly   = ("gly_count",       lambda x: round(100 * (x > 0).mean(), 1)),
        )
        .reset_index()
    )

    return per_seq_df, per_type_df


# ---------------------------------------------------------------------------
# HVR slice extraction
# ---------------------------------------------------------------------------

def extract_hvr_slices(
    aln:     MultipleSeqAlignment,
    hvr_df:  pd.DataFrame,
    adv_type: str,
    out_dir:  Path,
) -> None:
    """
    Write aligned and ungapped FASTA slices for every HVR.

    Files are named ``{adv_type}__{HVR}.aligned.fasta`` and
    ``{adv_type}__{HVR}.ungapped.fasta``.
    """
    aln_dir = out_dir / "HVR_aligned"
    ung_dir = out_dir / "HVR_ungapped"
    aln_dir.mkdir(parents=True, exist_ok=True)
    ung_dir.mkdir(parents=True, exist_ok=True)

    for _, hvr_row in hvr_df.iterrows():
        s     = int(hvr_row["aln_start"]) - 1
        e     = int(hvr_row["aln_end"])   - 1
        hname = str(hvr_row["HVR"])

        aln_out = aln_dir / f"{adv_type}__{hname}.aligned.fasta"
        ung_out = ung_dir / f"{adv_type}__{hname}.ungapped.fasta"

        with open(aln_out, "w") as fa, open(ung_out, "w") as fu:
            for rec in aln:
                seg = str(rec.seq)[s : e + 1]
                fa.write(f">{rec.id}\n{seg}\n")
                fu.write(f">{rec.id}\n{seg.replace('-', '')}\n")

    logger.info("HVR slices written for %s → %s", adv_type, out_dir)
