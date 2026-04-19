"""
src — HAdV Hexon HVR Analysis package.

Modules
-------
utils       : Config loading, logging, path helpers.
extractor   : GenBank → hexon FASTA extraction.
aligner     : External MSA tool wrappers (MAFFT / Clustal-Ω).
entropy     : Shannon entropy, HVR detection, per-sequence features.
visualiser  : Publication-quality figures.
pipeline    : End-to-end orchestrator (CLI entry point).
"""
