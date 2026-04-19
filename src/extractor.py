"""
extractor.py — Extract hexon CDS sequences from GenBank records.

Each GenBank file is parsed with Biopython.  The hexon CDS is identified by
scanning feature qualifiers (gene / product / note) for the keyword "hexon".
Nucleotide and amino-acid sequences are written to separate per-accession
FASTA files, and a mapping CSV is produced for downstream steps.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from src.utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ADJUST_POLICY: str = "trim"   # "trim" or "pad" — controlled via config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_hexon_feature(feature) -> bool:
    """Return True if a CDS feature is annotated as hexon."""
    if feature.type.lower() != "cds":
        return False
    qualifiers = feature.qualifiers
    combined_text = " ".join([
        " ".join(qualifiers.get("gene", [])),
        " ".join(qualifiers.get("product", [])),
        " ".join(qualifiers.get("note", [])),
    ]).lower()
    return "hexon" in combined_text


def _adjust_frame(seq: Seq, codon_start: int, policy: str = "trim") -> tuple[Seq, str]:
    """
    Adjust *seq* so its length is a multiple of 3 (clean translation frame).

    Parameters
    ----------
    seq         : Raw CDS nucleotide sequence.
    codon_start : GenBank codon_start qualifier (1-based).
    policy      : ``"trim"`` — drop trailing 1-2 nt; ``"pad"`` — add N(s).

    Returns
    -------
    (adjusted_seq, flag)  where flag is ``"ok" | "trim_N" | "pad_N"``.
    """
    s = seq[codon_start - 1:]
    remainder = len(s) % 3
    if remainder == 0:
        return s, "ok"
    if policy == "trim":
        return s[:-remainder], f"trim_{remainder}"
    return s + Seq("N" * (3 - remainder)), f"pad_{3 - remainder}"


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

def extract_hexon_records(
    gb_path: Path,
    frame_policy: str = "trim",
) -> list[tuple[SeqRecord, SeqRecord, dict]]:
    """
    Extract hexon CDS from a GenBank file.

    Returns a list of ``(nt_record, aa_record, info_dict)`` tuples.
    When multiple hexon CDS features exist, only the longest is kept.

    Parameters
    ----------
    gb_path      : Path to the ``.gb`` GenBank file.
    frame_policy : Frame-adjustment policy — ``"trim"`` or ``"pad"``.
    """
    record = next(SeqIO.parse(str(gb_path), "genbank"))
    hexon_features = [f for f in record.features if _is_hexon_feature(f)]

    if not hexon_features:
        return []

    results: list[tuple[SeqRecord, SeqRecord, dict]] = []

    for feat in hexon_features:
        q = feat.qualifiers
        nt_seq = feat.extract(record.seq)

        codon_start = int(q.get("codon_start", [1])[0])
        trans_table = int(q.get("transl_table", [1])[0])
        annotated_protein = "".join(q.get("translation", [])) or None

        adj_nt, frame_flag = _adjust_frame(nt_seq, codon_start, frame_policy)

        if annotated_protein:
            aa_seq = Seq(annotated_protein.replace(" ", "").replace("\n", ""))
        else:
            aa_seq = adj_nt.translate(table=trans_table, to_stop=True)

        accession = record.id
        product   = "; ".join(q.get("product", [])) or "hexon"
        gene      = "; ".join(q.get("gene",    [])) or "hexon"
        src_quals = record.features[0].qualifiers if record.features else {}
        isolate   = "; ".join(src_quals.get("isolate", []))
        strain    = "; ".join(src_quals.get("strain",  []))

        seq_id    = f"{accession}|hexon|ntlen={len(adj_nt)}|aalen={len(aa_seq)}"
        nt_record = SeqRecord(adj_nt, id=seq_id, description=product)
        aa_record = SeqRecord(aa_seq, id=seq_id, description=product)

        info = {
            "accession":              accession,
            "gene":                   gene,
            "product":                product,
            "nt_len":                 len(adj_nt),
            "aa_len":                 len(aa_seq),
            "frame_adjust":           frame_flag,
            "used_translation_qual":  bool(annotated_protein),
            "isolate":                isolate,
            "strain":                 strain,
        }
        results.append((nt_record, aa_record, info))

    # Keep only the longest (most complete) CDS when duplicates exist
    if len(results) > 1:
        results.sort(key=lambda x: x[2]["nt_len"], reverse=True)
        results = [results[0]]

    return results


# ---------------------------------------------------------------------------
# Batch extraction
# ---------------------------------------------------------------------------

def batch_extract(
    metadata: pd.DataFrame,
    raw_genbank_dir: Path,
    hexon_fasta_dir: Path,
    frame_policy: str = "trim",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract hexon sequences for every accession in *metadata*.

    Parameters
    ----------
    metadata         : DataFrame with at least columns
                       ``["accession", "type", "year", "country"]``.
    raw_genbank_dir  : Directory containing ``{accession}.gb`` files.
    hexon_fasta_dir  : Output directory for per-accession FASTA files.
    frame_policy     : Frame-adjustment policy.

    Returns
    -------
    mapping_df : Successful extractions with file paths and metadata.
    missing_df : Failed accessions with failure reasons.
    """
    hexon_fasta_dir.mkdir(parents=True, exist_ok=True)

    mapping_rows: list[dict] = []
    missing_rows: list[dict] = []

    for _, row in metadata.iterrows():
        accession = str(row["accession"])
        gb_file   = raw_genbank_dir / f"{accession}.gb"

        # ── missing GenBank file ──────────────────────────────────────────
        if not gb_file.exists():
            missing_rows.append({"accession": accession, "reason": "no_genbank_file"})
            logger.debug("Missing GenBank: %s", accession)
            continue

        # ── extraction ────────────────────────────────────────────────────
        try:
            hits = extract_hexon_records(gb_file, frame_policy)
        except Exception as exc:
            missing_rows.append({"accession": accession, "reason": f"error: {exc}"})
            logger.warning("Extraction error for %s: %s", accession, exc)
            continue

        if not hits:
            missing_rows.append({"accession": accession, "reason": "no_hexon_CDS"})
            logger.debug("No hexon CDS: %s", accession)
            continue

        nt_rec, aa_rec, info = hits[0]

        # Write per-accession FASTA files
        nt_out = hexon_fasta_dir / f"{accession}_hexon.nt.fasta"
        aa_out = hexon_fasta_dir / f"{accession}_hexon.aa.fasta"
        SeqIO.write(nt_rec, nt_out, "fasta")
        SeqIO.write(aa_rec, aa_out, "fasta")

        mapping_rows.append({
            "accession":    info["accession"],
            "type":         row.get("type",    ""),
            "year":         row.get("year",    ""),
            "country":      row.get("country", ""),
            "isolate":      info["isolate"],
            "strain":       info["strain"],
            "gene":         info["gene"],
            "product":      info["product"],
            "nt_len":       info["nt_len"],
            "aa_len":       info["aa_len"],
            "frame_adjust": info["frame_adjust"],
            "nt_fasta":     str(nt_out),
            "aa_fasta":     str(aa_out),
            "genbank_path": str(gb_file),
        })

    mapping_df = pd.DataFrame(mapping_rows)
    missing_df = pd.DataFrame(missing_rows)

    logger.info(
        "Extraction complete — success: %d | failed: %d",
        len(mapping_df), len(missing_df),
    )
    return mapping_df, missing_df


# ---------------------------------------------------------------------------
# Consolidation helpers
# ---------------------------------------------------------------------------

def _deduplicate_by_accession(records: list[SeqRecord]) -> list[SeqRecord]:
    """Keep the first occurrence of each accession (pre-``|`` token)."""
    seen: set[str] = set()
    unique: list[SeqRecord] = []
    for rec in records:
        acc = rec.id.split("|", 1)[0]
        if acc not in seen:
            seen.add(acc)
            unique.append(rec)
    return unique


def build_master_fastas(
    mapping_df: pd.DataFrame,
    hexon_fasta_dir: Path,
) -> tuple[Path, Path]:
    """
    Concatenate all per-accession FASTAs into two master files.

    Returns paths to ``hexon_all.nt.fasta`` and ``hexon_all.aa.fasta``.
    """
    nt_records: list[SeqRecord] = []
    aa_records: list[SeqRecord] = []

    for _, row in mapping_df.iterrows():
        nt_path = Path(row["nt_fasta"])
        aa_path = Path(row["aa_fasta"])
        if nt_path.exists():
            nt_records.extend(SeqIO.parse(str(nt_path), "fasta"))
        if aa_path.exists():
            aa_records.extend(SeqIO.parse(str(aa_path), "fasta"))

    nt_records = _deduplicate_by_accession(nt_records)
    aa_records = _deduplicate_by_accession(aa_records)

    master_nt = hexon_fasta_dir / "hexon_all.nt.fasta"
    master_aa = hexon_fasta_dir / "hexon_all.aa.fasta"
    SeqIO.write(nt_records, master_nt, "fasta")
    SeqIO.write(aa_records, master_aa, "fasta")

    logger.info(
        "Master FASTAs written — NT: %d seqs | AA: %d seqs",
        len(nt_records), len(aa_records),
    )
    return master_nt, master_aa


def split_by_type(
    mapping_df: pd.DataFrame,
    hexon_fasta_dir: Path,
) -> dict[str, tuple[Path, Path]]:
    """
    Write per-type NT and AA FASTA files.

    Returns a dict mapping ``type_label → (nt_path, aa_path)``.
    """
    master_nt = hexon_fasta_dir / "hexon_all.nt.fasta"
    master_aa = hexon_fasta_dir / "hexon_all.aa.fasta"

    all_nt = list(SeqIO.parse(str(master_nt), "fasta"))
    all_aa = list(SeqIO.parse(str(master_aa), "fasta"))

    type_paths: dict[str, tuple[Path, Path]] = {}

    for adv_type, sub in mapping_df.groupby("type"):
        acc_set = set(sub["accession"])

        nt_sub = [r for r in all_nt if r.id.split("|", 1)[0] in acc_set]
        aa_sub = [r for r in all_aa if r.id.split("|", 1)[0] in acc_set]

        nt_out = hexon_fasta_dir / f"hexon_{adv_type}.nt.fasta"
        aa_out = hexon_fasta_dir / f"hexon_{adv_type}.aa.fasta"

        if nt_sub:
            SeqIO.write(nt_sub, nt_out, "fasta")
        if aa_sub:
            SeqIO.write(aa_sub, aa_out, "fasta")

        type_paths[adv_type] = (nt_out, aa_out)
        logger.info("  %s — %d NT seqs, %d AA seqs", adv_type, len(nt_sub), len(aa_sub))

    return type_paths
