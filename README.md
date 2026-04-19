# HAdV Species B — Hexon Hypervariable Region (HVR) Analysis

<p align="center">
  <img src="outputs/figures/Fig1_entropy_overlay.png" alt="Entropy profile" width="80%">
</p>

> A production-grade bioinformatics pipeline for profiling antigenic diversity  
> in Human Adenovirus (HAdV) Species B hexon protein across 515+ sequences.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Pipeline Architecture](#pipeline-architecture)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Running the Pipeline](#running-the-pipeline)
- [Configuration](#configuration)
- [Testing](#testing)
- [Future Improvements](#future-improvements)
- [Dependencies](#dependencies)

---

## Project Overview

Human adenoviruses (HAdV) belonging to Species B — types **3, 7, 16, 21,** and **50** — are significant respiratory pathogens responsible for outbreaks in military personnel, hospitals, and immunocompromised populations globally.

The **hexon** protein is the most abundant capsid protein and the primary target of type-specific neutralising antibodies. Within hexon, seven **Hypervariable Regions (HVRs)** carry the antigenic epitopes that define adenovirus serotypes.

This pipeline provides a complete, reproducible, and modular framework for:

- Extracting hexon CDS sequences from GenBank records
- Performing multiple sequence alignment (MAFFT / Clustal-Ω)
- Computing per-site Shannon entropy to quantify sequence variability
- Automatically detecting and annotating HVRs
- Generating publication-quality figures of antigenic diversity patterns

---

## Problem Statement

> **How variable are the HVR regions of HAdV-B hexon across clinical isolates, and does variability differ between types?**

Understanding HVR variability is critical for:
- Vaccine design (identifying conserved vs. type-specific epitopes)
- Molecular typing (discriminating strains by HVR sequence)
- Outbreak surveillance (tracking emerging variants)

---

## Dataset

| Property | Value |
|----------|-------|
| Source | NCBI GenBank (curated HAdV-B accessions) |
| Total accessions | ~545 |
| Successfully extracted | **515** hexon sequences |
| Types covered | HAdV-3 (n=74), HAdV-7 (n=370), HAdV-16 (n=12), HAdV-21 (n=62), HAdV-50 (n=2) |
| Sequence type | Nucleotide + amino acid |
| Hexon length | ~934–950 AA (type-dependent) |
| Date range | Historical to 2024 |

---

## Pipeline Architecture

```
data/raw_genbank/        NCBI GenBank files (.gb)
       │
       ▼
  [ Stage 1: Extractor ]
  src/extractor.py       Hexon CDS extraction, frame correction
       │
       ▼
  [ Stage 2: Consolidation ]
  src/extractor.py       Master + per-type FASTA files
       │
       ▼
  [ Stage 3: Aligner ]
  src/aligner.py         MAFFT/Clustal-Ω multiple alignment
       │
       ▼
  [ Stage 4: Entropy & HVR ]
  src/entropy.py         Shannon entropy, HVR detection, per-seq features
       │
       ▼
  [ Stage 5: Visualiser ]
  src/visualiser.py      7 publication-quality figures
       │
       ▼
  outputs/figures/        PNG/PDF figures
  outputs/results/        TSV/CSV result tables
```

Each stage is a **pure Python module** — independently testable, importable, and reusable.

---

## Key Results

### HVR Count per Type

| Type | # HVRs detected | Entropy range |
|------|----------------|---------------|
| HAdV-3  | 10 | 0.01 – 0.28 bits |
| HAdV-7  | 9  | 0.02 – 0.24 bits |
| HAdV-16 | 6  | **0.55 – 0.79 bits** |
| HAdV-21 | 7  | 0.07 – 0.20 bits |

**Key finding:** HAdV-16 shows dramatically higher within-type HVR entropy than the other types, suggesting greater antigenic plasticity despite fewer sequences — a biologically relevant signal for this less-studied type.

### HVR Conservation (% AA identity vs. prototype)

- **HAdV-3/7/21:** Most HVRs are highly conserved (>90% ID), with a clear gradient from HVR1 (most conserved) to HVR7/8/9 (most variable).
- **HAdV-16:** Median identity in several HVRs drops to 60–70%, indicating within-type antigenically distinct variants.

---

## Repository Structure

```
hadv_hexon_analysis/
│
├── configs/
│   └── config.yaml              # All parameters in one place
│
├── data/
│   ├── raw_genbank/             # Input: {accession}.gb files
│   ├── hexon_fasta/             # Per-accession + master FASTAs
│   └── alignments/              # MAFFT-aligned FASTA files
│
├── notebooks/
│   └── HAdV_Hexon_HVR_Analysis.ipynb   # Clean presentation notebook
│
├── outputs/
│   ├── figures/                 # PNG figures (Figs 1–7)
│   ├── results/                 # TSV/CSV result tables
│   └── logs/                    # Pipeline run logs
│
├── src/
│   ├── __init__.py
│   ├── utils.py                 # Config, logging, path helpers
│   ├── extractor.py             # GenBank → hexon FASTA
│   ├── aligner.py               # MAFFT / Clustal-Ω wrappers
│   ├── entropy.py               # Shannon entropy + HVR calling
│   ├── visualiser.py            # All figures
│   └── pipeline.py              # End-to-end orchestrator (CLI)
│
├── tests/
│   └── test_pipeline.py         # pytest unit tests
│
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & set up environment

```bash
git clone https://github.com/yourusername/hadv-hexon-hvr.git
cd hadv-hexon-hvr

python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Install MAFFT (required for alignment)

| OS | Command |
|----|---------|
| Ubuntu/Debian | `sudo apt install mafft` |
| macOS (Homebrew) | `brew install mafft` |
| Windows | Download from https://mafft.cbrc.jp/alignment/software/ |

If MAFFT is not on your PATH, set `alignment.mafft_exe` in `configs/config.yaml`.

### 3. Add your data

Place GenBank files in `data/raw_genbank/` as `{accession}.gb`.  
Create `data/metadata.tsv` with columns: `accession`, `type`, `year`, `country`.

---

## Running the Pipeline

### Option A — Full pipeline via CLI

```bash
python -m src.pipeline
```

Flags:
```
--config path/to/config.yaml   # Use custom config (default: configs/config.yaml)
--skip-extract                 # Reuse existing hexon_mapping.csv
--skip-align                   # Skip alignment step (use existing .aln files)
--base-dir /path/to/project    # Set project root
```

### Option B — Interactive notebook

```bash
jupyter lab notebooks/HAdV_Hexon_HVR_Analysis.ipynb
```

### Option C — Import specific modules

```python
from src.entropy import compute_entropy_profile, call_hvrs, smooth_entropy
from Bio import AlignIO

aln = AlignIO.read("data/alignments/hexon_HAdV-3.aa.aln.fasta", "fasta")
entropy = smooth_entropy(compute_entropy_profile(aln), window=7)
hvr_df  = call_hvrs(entropy, threshold=0.3, min_length=5)
print(hvr_df)
```

---

## Configuration

All parameters live in `configs/config.yaml` — no hardcoded paths anywhere.

Key settings:

```yaml
analysis:
  types: [HAdV-3, HAdV-7, HAdV-16, HAdV-21]

hvr_detection:
  entropy_threshold: 0.3     # bits; tune to adjust HVR sensitivity
  min_hvr_length: 5          # minimum consecutive variable sites
  merge_gap: 3               # merge HVRs separated by ≤ N conserved sites
  window_size: 7             # sliding window for entropy smoothing

alignment:
  tool: mafft
  threads: 4
```

---

## Testing

```bash
pytest tests/ -v
```

Tests cover:
- Hexon feature detection (gene / product / note qualifiers)
- Frame adjustment logic (trim and pad policies)
- Shannon entropy calculation edge cases (gaps, uniform, all-gap)
- HVR detection (single HVR, merging, minimum length filter, empty output)
- Config loading

---

## Future Improvements

| Priority | Improvement |
|----------|-------------|
| High | Add Snakemake / Nextflow workflow for HPC parallelism |
| High | Integrate NCBI Entrez API for automated GenBank download |
| Medium | Add sequence logo generation per HVR (logomaker) |
| Medium | Phylogenetic tree reconstruction (IQ-TREE / RAxML integration) |
| Medium | dN/dS calculation across HVR codons |
| Low | Interactive dashboard (Plotly / Streamlit) |
| Low | Docker container for fully reproducible environment |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `biopython` | GenBank parsing, sequence I/O, alignment reading |
| `pandas` | Data manipulation and result tables |
| `numpy` | Entropy computation and array operations |
| `matplotlib` | All visualisations |
| `seaborn` | Plot styling |
| `pyyaml` | Configuration loading |
| `pytest` | Unit testing |

External tools: **MAFFT** (≥7.0) or **Clustal-Ω** (≥1.2).

---

## Citation

If you use this pipeline, please cite the underlying tools:

- Katoh & Standley (2013) *MAFFT Multiple Sequence Alignment Software*. Mol Biol Evol.
- Cock et al. (2009) *Biopython*. Bioinformatics.

---

*Built as part of a 3rd semester bioinformatics research project.*  
*Refactored into production-grade code for portfolio and research reproducibility.*
