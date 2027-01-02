# Test 14: Verify category-level quality counts

def test_category_quality_consistency(
    quality_sample,
    quality_flags
):

    # Calculate flagged image counts from the sample.
    sample_summary = (
        quality_sample
        .groupby("Category")["Review_Flag"]
        .sum()
        .sort_index()
    )

    # Verify that the flags report contains only flagged images.
    assert quality_flags["Review_Flag"].eq(True).all()

    # Ensure the report contains no unexpected categories.
    assert set(quality_flags["Category"]).issubset(
        set(sample_summary.index)
    )

    # Aggregate individual flagged records by category.
    saved_summary = (
        quality_flags
        .groupby("Category")["Review_Flag"]
        .sum()
        .reindex(sample_summary.index, fill_value=0)
        .sort_index()
    )

    # Compare calculated and saved category counts.
    pd.testing.assert_series_equal(
        sample_summary,
        saved_summary,
        check_dtype=False
    )