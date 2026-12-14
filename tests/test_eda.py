import json
from pathlib import Path

import pandas as pd
import pytest


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# EDA reports directory
REPORTS_DIR = (
    PROJECT_ROOT / "artifacts" / "eda" / "reports"
)


# Load EDA JSON report
@pytest.fixture(scope="module")
def eda_report():

    report_path = REPORTS_DIR / "eda_report.json"

    assert report_path.exists(), (
        "EDA JSON report does not exist."
    )

    with open(report_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Load image quality sample
@pytest.fixture(scope="module")
def quality_sample():

    return pd.read_csv(
        REPORTS_DIR / "training_image_quality_sample.csv"
    )


# Load quality flags summary
@pytest.fixture(scope="module")
def quality_flags():

    return pd.read_csv(
        REPORTS_DIR / "training_image_quality_flags.csv"
    )


# Test 1: Verify EDA report directory
def test_eda_directory_exists():

    assert REPORTS_DIR.is_dir()


# Test 2: Verify total image count
def test_total_image_count(eda_report):

    assert eda_report["image_records"] == 114981


# Test 3: Verify XML record count
def test_xml_record_count(eda_report):

    assert eda_report["xml_records"] == 1604


# Test 4: Verify unique writer count
def test_unique_writer_count(eda_report):

    assert eda_report["unique_writers"] == 310


# Test 5: Verify writer split overlap
def test_writer_overlap(eda_report):

    assert eda_report["writer_overlap"] == 0


# Test 6: Verify writer identity consistency
def test_page_writer_mismatches(eda_report):

    assert eda_report["page_writer_mismatches"] == 0


# Test 7: Verify resolved image paths
def test_resolved_image_paths(eda_report):

    assert eda_report["missing_resolved_paths"] == 0


# Test 8: Verify parent page references
def test_parent_page_records(eda_report):

    assert eda_report["missing_parent_page_records"] == 0


# Test 9: Verify category count consistency
def test_category_count_consistency(eda_report):

    total = sum(
        eda_report["category_counts"].values()
    )

    assert total == eda_report["image_records"]


# Test 10: Verify split count consistency
def test_split_count_consistency(eda_report):

    total = sum(
        eda_report["split_counts"].values()
    )

    assert total == eda_report["image_records"]


# Test 11: Verify quality sample size
def test_quality_sample_size(
    eda_report,
    quality_sample
):

    assert len(quality_sample) == (
        eda_report["quality_sample_size"]
    )


# Test 12: Verify quality flag consistency
def test_quality_flag_consistency(
    eda_report,
    quality_sample,
    quality_flags
):

    sample_count = int(
        quality_sample["Review_Flag"].sum()
    )

    summary_count = int(
        quality_flags["Review_Flag"].sum()
    )

    json_count = int(
        eda_report["quality_review_flags"]
    )

    assert sample_count == summary_count == json_count


# Test 13: Verify quality analysis uses training data
def test_quality_sample_split(quality_sample):

    assert quality_sample["Split"].eq("train").all()


# Test 14: Verify category-level quality counts
def test_category_quality_consistency(
    quality_sample,
    quality_flags
):

    sample_summary = (
        quality_sample
        .groupby("Category")["Review_Flag"]
        .sum()
        .sort_index()
    )

    saved_summary = (
        quality_flags
        .set_index("Category")["Review_Flag"]
        .sort_index()
    )

    pd.testing.assert_series_equal(
        sample_summary,
        saved_summary,
        check_dtype=False
    )