"""
tests/test_pipeline.py — Unit tests for the HAdV hexon HVR pipeline.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


# ---------------------------------------------------------------------------
# extractor tests
# ---------------------------------------------------------------------------

class TestAdjustFrame:
    def test_no_adjustment_needed(self):
        from src.extractor import _adjust_frame
        seq = Seq("ATGATG")
        out, flag = _adjust_frame(seq, codon_start=1, policy="trim")
        assert flag == "ok"
        assert len(out) % 3 == 0

    def test_trim_policy(self):
        from src.extractor import _adjust_frame
        seq = Seq("ATGATGA")          # 7 nt → trim 1
        out, flag = _adjust_frame(seq, codon_start=1, policy="trim")
        assert "trim" in flag
        assert len(out) % 3 == 0

    def test_pad_policy(self):
        from src.extractor import _adjust_frame
        seq = Seq("ATGATGA")          # 7 nt → pad 2
        out, flag = _adjust_frame(seq, codon_start=1, policy="pad")
        assert "pad" in flag
        assert len(out) % 3 == 0

    def test_codon_start_offset(self):
        from src.extractor import _adjust_frame
        seq = Seq("XXXATGATG")        # codon_start=4 → start from position 3
        out, flag = _adjust_frame(seq, codon_start=4, policy="trim")
        assert len(out) % 3 == 0


class TestIsHexonFeature:
    def test_hexon_cds(self):
        from src.extractor import _is_hexon_feature
        from Bio.SeqFeature import SeqFeature, FeatureLocation

        feat = SeqFeature(FeatureLocation(0, 100), type="CDS",
                          qualifiers={"gene": ["hexon"]})
        assert _is_hexon_feature(feat) is True

    def test_non_hexon_cds(self):
        from src.extractor import _is_hexon_feature
        from Bio.SeqFeature import SeqFeature, FeatureLocation

        feat = SeqFeature(FeatureLocation(0, 100), type="CDS",
                          qualifiers={"gene": ["fiber"]})
        assert _is_hexon_feature(feat) is False

    def test_non_cds_feature(self):
        from src.extractor import _is_hexon_feature
        from Bio.SeqFeature import SeqFeature, FeatureLocation

        feat = SeqFeature(FeatureLocation(0, 100), type="gene",
                          qualifiers={"gene": ["hexon"]})
        assert _is_hexon_feature(feat) is False

    def test_product_qualifier(self):
        from src.extractor import _is_hexon_feature
        from Bio.SeqFeature import SeqFeature, FeatureLocation

        feat = SeqFeature(FeatureLocation(0, 100), type="CDS",
                          qualifiers={"product": ["hexon protein"]})
        assert _is_hexon_feature(feat) is True


# ---------------------------------------------------------------------------
# entropy tests
# ---------------------------------------------------------------------------

class TestColumnEntropy:
    def test_uniform_column_max_entropy(self):
        from src.entropy import column_entropy
        col = list("ACGT")    # H = 2.0 bits
        h = column_entropy(col)
        assert abs(h - 2.0) < 1e-6

    def test_constant_column_zero_entropy(self):
        from src.entropy import column_entropy
        col = list("AAAA")
        h = column_entropy(col)
        assert h == pytest.approx(0.0)

    def test_gaps_excluded(self):
        from src.entropy import column_entropy
        col = ["A", "A", "-", "-"]   # effective: AA → H=0
        h = column_entropy(col)
        assert h == pytest.approx(0.0)

    def test_all_gaps_zero(self):
        from src.entropy import column_entropy
        h = column_entropy(["--", "-"])
        assert h == 0.0


class TestSmoothEntropy:
    def test_output_length_preserved(self):
        from src.entropy import smooth_entropy
        arr = np.random.rand(100)
        out = smooth_entropy(arr, window=7)
        assert len(out) == len(arr)

    def test_window_1_identity(self):
        from src.entropy import smooth_entropy
        arr = np.arange(10, dtype=float)
        out = smooth_entropy(arr, window=1)
        np.testing.assert_array_almost_equal(arr, out)


class TestCallHvrs:
    def _make_entropy(self, length: int, high_indices: list[tuple[int, int]]) -> np.ndarray:
        arr = np.zeros(length)
        for s, e in high_indices:
            arr[s:e] = 0.8
        return arr

    def test_detects_single_hvr(self):
        from src.entropy import call_hvrs
        entropy = self._make_entropy(100, [(30, 45)])
        hvr_df = call_hvrs(entropy, threshold=0.3, min_length=5, merge_gap=3)
        assert len(hvr_df) == 1
        assert hvr_df.iloc[0]["HVR"] == "HVR1"

    def test_merges_close_hvrs(self):
        from src.entropy import call_hvrs
        # Two variable windows separated by 2 conserved sites (≤ merge_gap=3)
        entropy = self._make_entropy(100, [(20, 30), (33, 43)])
        hvr_df = call_hvrs(entropy, threshold=0.3, min_length=5, merge_gap=3)
        assert len(hvr_df) == 1

    def test_does_not_merge_distant_hvrs(self):
        from src.entropy import call_hvrs
        entropy = self._make_entropy(100, [(20, 30), (50, 60)])
        hvr_df = call_hvrs(entropy, threshold=0.3, min_length=5, merge_gap=3)
        assert len(hvr_df) == 2

    def test_minimum_length_filter(self):
        from src.entropy import call_hvrs
        entropy = self._make_entropy(100, [(20, 23)])   # only 3 columns → < min_length=5
        hvr_df = call_hvrs(entropy, threshold=0.3, min_length=5, merge_gap=3)
        assert len(hvr_df) == 0

    def test_returns_dataframe_with_expected_columns(self):
        from src.entropy import call_hvrs
        entropy = self._make_entropy(100, [(40, 55)])
        hvr_df = call_hvrs(entropy, threshold=0.3, min_length=5, merge_gap=3)
        assert set(hvr_df.columns) >= {"HVR", "aln_start", "aln_end", "length", "mean_entropy"}

    def test_empty_result_for_no_variable_sites(self):
        from src.entropy import call_hvrs
        entropy = np.zeros(100)
        hvr_df = call_hvrs(entropy, threshold=0.3, min_length=5, merge_gap=3)
        assert len(hvr_df) == 0


# ---------------------------------------------------------------------------
# utils tests
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_missing_file_raises(self, tmp_path):
        from src.utils import load_config
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.yaml")

    def test_valid_yaml_loads(self, tmp_path):
        import yaml
        from src.utils import load_config

        cfg = {"key": "value", "nested": {"a": 1}}
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text(yaml.dump(cfg))

        loaded = load_config(cfg_file)
        assert loaded["key"] == "value"
        assert loaded["nested"]["a"] == 1
