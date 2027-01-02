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

    assert quality_flags["Review_Flag"].eq(True).all()

    assert set(quality_flags["Category"]).issubset(
        set(sample_summary.index)
    )

    saved_summary = (
        quality_flags
        .groupby("Category")["Review_Flag"]
        .sum()
        .reindex(sample_summary.index, fill_value=0)
        .sort_index()
    )

    pd.testing.assert_series_equal(
        sample_summary,
        saved_summary,
        check_dtype=False
    )