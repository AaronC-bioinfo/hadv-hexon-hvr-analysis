"""
aligner.py — Run external multiple-sequence alignment tools (MAFFT / Clustal-Ω)
and validate the resulting alignment files.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Literal

from Bio import AlignIO

from src.utils import get_logger

logger = get_logger(__name__)

AlignerName = Literal["mafft", "clustalo"]


# ---------------------------------------------------------------------------
# Aligner detection
# ---------------------------------------------------------------------------

def find_aligner(
    tool: AlignerName = "mafft",
    exe_override: str | None = None,
) -> str:
    """
    Locate the aligner executable.

    Priority:
    1. ``exe_override`` if provided.
    2. System PATH (``shutil.which``).

    Raises ``RuntimeError`` if the executable cannot be found.
    """
    if exe_override:
        if not Path(exe_override).exists():
            raise RuntimeError(
                f"Provided aligner path does not exist: {exe_override}"
            )
        return exe_override

    candidates = {
        "mafft":   ["mafft", "mafft.bat"],
        "clustalo": ["clustalo", "clustalo.exe"],
    }

    for name in candidates.get(tool, []):
        found = shutil.which(name)
        if found:
            logger.debug("Found %s at: %s", tool, found)
            return found

    raise RuntimeError(
        f"'{tool}' not found on PATH. Install it or set aligner.{tool}_exe "
        "in configs/config.yaml."
    )


# ---------------------------------------------------------------------------
# Alignment runners
# ---------------------------------------------------------------------------

def _run_mafft(exe: str, input_fasta: Path, output_fasta: Path, threads: int = 4) -> None:
    cmd = [exe, "--auto", "--thread", str(threads), str(input_fasta)]
    logger.debug("MAFFT cmd: %s", " ".join(cmd))
    with open(output_fasta, "w", encoding="utf-8") as fout:
        result = subprocess.run(
            cmd, check=True, stdout=fout, stderr=subprocess.PIPE
        )
    if result.returncode != 0:
        raise RuntimeError(f"MAFFT failed:\n{result.stderr.decode()}")


def _run_clustalo(exe: str, input_fasta: Path, output_fasta: Path, threads: int = 4) -> None:
    cmd = [
        exe,
        "-i", str(input_fasta),
        "-o", str(output_fasta),
        "--force",
        f"--threads={threads}",
    ]
    logger.debug("Clustal-Ω cmd: %s", " ".join(cmd))
    result = subprocess.run(cmd, check=True, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"Clustal-Ω failed:\n{result.stderr.decode()}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def align_fasta(
    input_fasta: Path,
    output_fasta: Path,
    tool: AlignerName = "mafft",
    exe: str | None = None,
    threads: int = 4,
) -> Path:
    """
    Align sequences in *input_fasta* and write results to *output_fasta*.

    Parameters
    ----------
    input_fasta  : Un-aligned FASTA file.
    output_fasta : Destination for the aligned FASTA.
    tool         : ``"mafft"`` (default) or ``"clustalo"``.
    exe          : Full path to the aligner executable (auto-detected if None).
    threads      : CPU threads to request.

    Returns
    -------
    output_fasta path on success.
    """
    output_fasta.parent.mkdir(parents=True, exist_ok=True)

    if not input_fasta.exists():
        raise FileNotFoundError(f"Input FASTA not found: {input_fasta}")

    exe_path = find_aligner(tool, exe)
    logger.info("Aligning %s → %s using %s", input_fasta.name, output_fasta.name, tool)

    if tool == "mafft":
        _run_mafft(exe_path, input_fasta, output_fasta, threads)
    elif tool == "clustalo":
        _run_clustalo(exe_path, input_fasta, output_fasta, threads)
    else:
        raise ValueError(f"Unsupported aligner: {tool}")

    logger.info("Alignment written: %s", output_fasta)
    return output_fasta


# ---------------------------------------------------------------------------
# Alignment QC
# ---------------------------------------------------------------------------

def alignment_qc(aln_path: Path) -> dict:
    """
    Compute quick QC metrics for an aligned FASTA.

    Returns a dict with keys:
    ``file, n_seqs, aln_len, gap_fraction, mean_seq_len``.
    """
    if not aln_path.exists():
        raise FileNotFoundError(f"Alignment not found: {aln_path}")

    aln = AlignIO.read(str(aln_path), "fasta")
    n_seqs = len(aln)
    aln_len = aln.get_alignment_length()
    gap_count = sum(rec.seq.count("-") for rec in aln)
    gap_fraction = gap_count / (n_seqs * aln_len) if (n_seqs * aln_len) > 0 else 0.0
    mean_seq_len = sum(len(rec.seq.replace("-", "")) for rec in aln) / n_seqs

    metrics = {
        "file":          aln_path.name,
        "n_seqs":        n_seqs,
        "aln_len":       aln_len,
        "gap_fraction":  round(gap_fraction, 4),
        "mean_seq_len":  round(mean_seq_len, 1),
    }
    logger.info(
        "QC [%s]: %d seqs | aln_len %d | gap %.1f%%",
        aln_path.name, n_seqs, aln_len, gap_fraction * 100,
    )
    return metrics
