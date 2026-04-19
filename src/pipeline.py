"""
pipeline.py — End-to-end HAdV hexon HVR analysis pipeline.

Run from the project root:

    python -m src.pipeline                          # uses configs/config.yaml
    python -m src.pipeline --config path/to/cfg.yaml
    python -m src.pipeline --skip-align             # skip alignment step
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import AlignIO

from src.aligner import align_fasta, alignment_qc
from src.entropy import (
    call_hvrs,
    compute_entropy_profile,
    compute_hvr_features,
    extract_hvr_slices,
    smooth_entropy,
)
from src.extractor import (
    batch_extract,
    build_master_fastas,
    split_by_type,
)
from src.utils import get_logger, load_config, project_paths
from src.visualiser import generate_all_figures

logger = get_logger(__name__, log_dir="outputs/logs")


# ---------------------------------------------------------------------------
# Individual pipeline stages
# ---------------------------------------------------------------------------

def stage_extract(cfg: dict, paths: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 1 — Extract hexon sequences from GenBank files."""
    logger.info("═══ STAGE 1: Hexon Extraction ═══")

    meta_path = paths["data_dir"] / "metadata.tsv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {meta_path}\n"
            "Expected a TSV with columns: accession, type, year, country"
        )
    metadata = pd.read_csv(meta_path, sep="\t", dtype=str)
    logger.info("Loaded metadata: %d accessions", len(metadata))

    policy = cfg["extraction"]["frame_adjust_policy"]
    mapping_df, missing_df = batch_extract(
        metadata,
        raw_genbank_dir=paths["raw_genbank_dir"],
        hexon_fasta_dir=paths["hexon_fasta_dir"],
        frame_policy=policy,
    )

    # Save tables
    results_dir = paths["results_dir"]
    mapping_df.to_csv(results_dir / "hexon_mapping.csv",  index=False)
    missing_df.to_csv(results_dir / "hexon_missing.csv",  index=False)

    logger.info(
        "Stage 1 done — extracted: %d | missing: %d",
        len(mapping_df), len(missing_df),
    )
    return mapping_df, missing_df


def stage_consolidate(cfg: dict, paths: dict, mapping_df: pd.DataFrame) -> None:
    """Stage 2 — Build master + per-type FASTA files."""
    logger.info("═══ STAGE 2: FASTA Consolidation ═══")

    build_master_fastas(mapping_df, paths["hexon_fasta_dir"])
    split_by_type(mapping_df, paths["hexon_fasta_dir"])

    logger.info("Stage 2 done.")


def stage_align(cfg: dict, paths: dict) -> None:
    """Stage 3 — Align sequences with MAFFT / Clustal-Ω."""
    logger.info("═══ STAGE 3: Multiple Sequence Alignment ═══")

    aln_cfg  = cfg.get("alignment", {})
    tool     = aln_cfg.get("tool", "mafft")
    threads  = aln_cfg.get("threads", 4)
    exe      = aln_cfg.get(f"{tool}_exe")          # None → auto-detect
    fasta_dir = paths["hexon_fasta_dir"]
    aln_dir   = paths["alignments_dir"]

    # Align master + per-type AA FASTAs
    targets: list[tuple[Path, Path]] = [
        (fasta_dir / "hexon_all.nt.fasta", aln_dir / "hexon_all.nt.aln.fasta"),
        (fasta_dir / "hexon_all.aa.fasta", aln_dir / "hexon_all.aa.aln.fasta"),
    ]
    for adv_type in cfg["analysis"]["types"]:
        targets.append((
            fasta_dir / f"hexon_{adv_type}.aa.fasta",
            aln_dir   / f"hexon_{adv_type}.aa.aln.fasta",
        ))

    for inp, out in targets:
        if not inp.exists():
            logger.warning("Skipping alignment — input missing: %s", inp)
            continue
        align_fasta(inp, out, tool=tool, exe=exe, threads=threads)
        alignment_qc(out)

    logger.info("Stage 3 done.")


def stage_entropy_hvr(cfg: dict, paths: dict) -> tuple[
    dict[str, np.ndarray],
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Stage 4 — Entropy profiling and HVR detection."""
    logger.info("═══ STAGE 4: Entropy & HVR Detection ═══")

    hvr_cfg   = cfg.get("hvr_detection", {})
    aln_dir   = paths["alignments_dir"]
    results   = paths["results_dir"]
    types     = cfg["analysis"]["types"]

    # Load optional seq_type_key for metadata
    key_path = paths["data_dir"] / "seq_type_key.tsv"
    seq_key  = pd.read_csv(key_path, sep="\t") if key_path.exists() else None

    entropy_data:   dict[str, np.ndarray]  = {}
    hvr_data:       dict[str, pd.DataFrame] = {}
    all_per_seq:    list[pd.DataFrame]      = []
    all_per_type:   list[pd.DataFrame]      = []

    for adv_type in types:
        aln_path = aln_dir / f"hexon_{adv_type}.aa.aln.fasta"
        if not aln_path.exists():
            logger.warning("Alignment not found for %s — skipping", adv_type)
            continue

        aln  = AlignIO.read(str(aln_path), "fasta")
        raw  = compute_entropy_profile(aln)
        smth = smooth_entropy(raw, window=hvr_cfg.get("window_size", 7))
        hvr_df = call_hvrs(
            smth,
            threshold  = hvr_cfg.get("entropy_threshold",  0.3),
            min_length = hvr_cfg.get("min_hvr_length",      5),
            merge_gap  = hvr_cfg.get("merge_gap",           3),
        )

        entropy_data[adv_type] = smth
        hvr_data[adv_type]     = hvr_df

        # Save HVR calls
        hvr_df.to_csv(results / f"{adv_type}_HVR_calls.tsv", sep="\t", index=False)
        np.savetxt(results / f"{adv_type}_entropy.tsv", smth, delimiter="\t")

        # Per-sequence features
        per_seq_df, per_type_df = compute_hvr_features(
            aln, hvr_df, adv_type, seq_key=seq_key
        )
        if not per_seq_df.empty:
            all_per_seq.append(per_seq_df)
        if not per_type_df.empty:
            all_per_type.append(per_type_df)

        # HVR slice FASTAs
        extract_hvr_slices(aln, hvr_df, adv_type, results / "HVR_slices")

    combined_per_seq  = pd.concat(all_per_seq,  ignore_index=True) if all_per_seq  else pd.DataFrame()
    combined_per_type = pd.concat(all_per_type, ignore_index=True) if all_per_type else pd.DataFrame()

    combined_per_seq.to_csv(results / "HVR_per_sequence_features.tsv",  sep="\t", index=False)
    combined_per_type.to_csv(results / "HVR_summary_by_type.tsv",       sep="\t", index=False)

    logger.info("Stage 4 done — types processed: %d", len(entropy_data))
    return entropy_data, hvr_data, combined_per_seq, combined_per_type


def stage_visualise(
    cfg:          dict,
    paths:        dict,
    entropy_data: dict[str, np.ndarray],
    hvr_data:     dict[str, pd.DataFrame],
    per_seq_df:   pd.DataFrame,
    per_type_df:  pd.DataFrame,
    mapping_df:   pd.DataFrame,
) -> None:
    """Stage 5 — Generate all publication-quality figures."""
    logger.info("═══ STAGE 5: Visualisation ═══")

    generate_all_figures(
        entropy_data  = entropy_data,
        hvr_data      = hvr_data,
        per_seq_df    = per_seq_df,
        per_type_df   = per_type_df,
        mapping_df    = mapping_df,
        figures_dir   = paths["figures_dir"],
        cfg           = cfg,
    )
    logger.info("Stage 5 done.")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    config_path:  str | Path = "configs/config.yaml",
    skip_extract: bool = False,
    skip_align:   bool = False,
    base_dir:     str | Path = ".",
) -> None:
    """
    Execute the full HAdV hexon HVR pipeline.

    Parameters
    ----------
    config_path  : Path to the YAML config file.
    skip_extract : Skip Stage 1 (load existing hexon_mapping.csv instead).
    skip_align   : Skip Stage 3 (alignments assumed to already exist).
    base_dir     : Project root directory.
    """
    t0  = time.perf_counter()
    cfg = load_config(config_path)
    paths = project_paths(cfg, base=base_dir)

    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║  HAdV Hexon HVR Pipeline  v1.0           ║")
    logger.info("╚══════════════════════════════════════════╝")

    # ── Stage 1 ─────────────────────────────────────────────────────────
    if skip_extract:
        mapping_csv = paths["results_dir"] / "hexon_mapping.csv"
        if not mapping_csv.exists():
            logger.error("--skip-extract requested but hexon_mapping.csv not found.")
            sys.exit(1)
        mapping_df = pd.read_csv(mapping_csv)
        logger.info("Loaded existing mapping: %d records", len(mapping_df))
    else:
        mapping_df, _ = stage_extract(cfg, paths)

    # ── Stage 2 ─────────────────────────────────────────────────────────
    stage_consolidate(cfg, paths, mapping_df)

    # ── Stage 3 ─────────────────────────────────────────────────────────
    if not skip_align:
        stage_align(cfg, paths)
    else:
        logger.info("Skipping alignment (--skip-align).")

    # ── Stage 4 ─────────────────────────────────────────────────────────
    entropy_data, hvr_data, per_seq_df, per_type_df = stage_entropy_hvr(cfg, paths)

    # ── Stage 5 ─────────────────────────────────────────────────────────
    stage_visualise(cfg, paths, entropy_data, hvr_data, per_seq_df, per_type_df, mapping_df)

    elapsed = time.perf_counter() - t0
    logger.info("Pipeline complete in %.1f s", elapsed)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HAdV Hexon HVR Analysis Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--skip-extract", action="store_true",
        help="Skip Stage 1 (use existing hexon_mapping.csv).",
    )
    parser.add_argument(
        "--skip-align", action="store_true",
        help="Skip Stage 3 (use existing alignment files).",
    )
    parser.add_argument(
        "--base-dir", default=".",
        help="Project root directory.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(
        config_path  = args.config,
        skip_extract = args.skip_extract,
        skip_align   = args.skip_align,
        base_dir     = args.base_dir,
    )
