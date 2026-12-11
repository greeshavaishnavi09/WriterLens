
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from Handwriting_Verification_Using_Siamese_Neural_Networks.entity.config_entity import EDAConfig


logger = logging.getLogger(__name__)


class ExploratoryDataAnalysis:

    def __init__(self, config: EDAConfig):

        self.config = config

        self.inventory_df = pd.DataFrame()
        self.image_df = pd.DataFrame()
        self.xml_df = pd.DataFrame()
        self.writer_df = pd.DataFrame()
        self.resolved_reference_df = pd.DataFrame()

        self.dimension_df = pd.DataFrame()
        self.pair_df = pd.DataFrame()
        self.quality_df = pd.DataFrame()

        self.summary = {}

    # ==================================================
    # 1. Save reports
    # ==================================================

    def save_csv(self, dataframe, filename, index=False):

        output_path = self.config.reports_dir / filename

        dataframe.to_csv(
            output_path,
            index=index
        )

        logger.info("Report saved: %s", output_path)

    def save_json(self, data, filename):

        output_path = self.config.reports_dir / filename

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                allow_nan=False
            )

        logger.info("JSON report saved: %s", output_path)

    # ==================================================
    # 2. Load ingestion and validation artifacts
    # ==================================================

    def load_metadata(self):

        logger.info("Loading EDA input artifacts.")

        self.inventory_df = pd.read_csv(
            self.config.inventory_file
        )

        self.image_df = pd.read_csv(
            self.config.image_inspection_file
        )

        self.xml_df = pd.read_csv(
            self.config.xml_inspection_file,
            dtype={"Writer_ID": "string"}
        )

        self.writer_df = pd.read_csv(
            self.config.writer_statistics_file,
            dtype={"Writer_ID": "string"}
        )

        self.resolved_reference_df = pd.read_csv(
            self.config.resolved_references_file,
            dtype={"Writer_ID": "string"}
        )

        # Normalize writer identifiers
        for dataframe in [
            self.xml_df,
            self.writer_df,
            self.resolved_reference_df
        ]:

            dataframe["Writer_ID"] = (
                dataframe["Writer_ID"]
                .str.strip()
                .str.lstrip("0")
                .replace("", "0")
            )

        self.summary["dataset"] = "CVL"

        self.summary["image_records"] = int(
            len(self.image_df)
        )

        self.summary["xml_records"] = int(
            len(self.xml_df)
        )

        self.summary["unique_writers"] = int(
            self.writer_df["Writer_ID"].nunique()
        )

        logger.info("EDA metadata loaded successfully.")

    # ==================================================
    # 3. Missing-value analysis
    # ==================================================

    def analyze_missing_values(self):

        logger.info("Analyzing missing values.")

        datasets = {
            "inventory": self.inventory_df,
            "images": self.image_df,
            "xml": self.xml_df,
            "writers": self.writer_df,
            "resolved_references": self.resolved_reference_df
        }

        records = []

        for name, dataframe in datasets.items():

            for column in dataframe.columns:

                missing_count = int(
                    dataframe[column].isna().sum()
                )

                missing_percentage = (
                    missing_count / len(dataframe) * 100
                    if len(dataframe) > 0
                    else 0.0
                )

                records.append({
                    "Dataset": name,
                    "Column": column,
                    "Missing_Count": missing_count,
                    "Missing_Percentage": round(
                        missing_percentage, 4
                    )
                })

        missing_df = pd.DataFrame(records)

        self.save_csv(
            missing_df,
            "missing_value_analysis.csv"
        )

    # ==================================================
    # 4. Dataset distribution
    # ==================================================

    def analyze_dataset_distribution(self):

        logger.info("Analyzing dataset distribution.")

        distribution = (
            self.image_df
            .groupby(["Split", "Category"])
            .size()
            .rename("Image_Count")
            .reset_index()
        )

        self.save_csv(
            distribution,
            "image_category_distribution.csv"
        )

        self.summary["category_counts"] = {
            str(key): int(value)
            for key, value in
            self.image_df["Category"].value_counts().items()
        }

        self.summary["split_counts"] = {
            str(key): int(value)
            for key, value in
            self.image_df["Split"].value_counts().items()
        }

        if self.config.generate_plots:

            pivot_df = distribution.pivot(
                index="Category",
                columns="Split",
                values="Image_Count"
            ).fillna(0)

            ax = pivot_df.plot(
                kind="bar",
                figsize=(10, 6)
            )

            ax.set_title("CVL Dataset Distribution")
            ax.set_xlabel("Image Category")
            ax.set_ylabel("Number of Images")

            plt.xticks(rotation=0)
            plt.tight_layout()

            plt.savefig(
                self.config.plots_dir /
                "dataset_distribution.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()

    # ==================================================
    # 5. Writer distribution and overlap
    # ==================================================

    def analyze_writer_distribution(self):

        logger.info("Analyzing writer distribution.")

        writer_summary = (
            self.writer_df
            .groupby("Split")
            .agg(
                Total_Writers=("Writer_ID", "nunique"),
                Total_Samples=("Sample_Count", "sum"),
                Minimum_Samples=("Sample_Count", "min"),
                Maximum_Samples=("Sample_Count", "max"),
                Average_Samples=("Sample_Count", "mean")
            )
            .reset_index()
        )

        self.save_csv(
            writer_summary,
            "writer_distribution.csv"
        )

        train_writers = set(
            self.writer_df.loc[
                self.writer_df["Split"] == "train",
                "Writer_ID"
            ].dropna()
        )

        test_writers = set(
            self.writer_df.loc[
                self.writer_df["Split"] == "test",
                "Writer_ID"
            ].dropna()
        )

        overlapping_writers = (
            train_writers.intersection(test_writers)
        )

        overlap_report = {
            "train_writers": len(train_writers),
            "test_writers": len(test_writers),
            "overlapping_writers": len(overlapping_writers),
            "overlapping_ids": sorted(overlapping_writers)
        }

        self.save_json(
            overlap_report,
            "writer_overlap.json"
        )

        self.summary["writer_overlap"] = len(
            overlapping_writers
        )

        self.summary["train_writers"] = len(train_writers)
        self.summary["test_writers"] = len(test_writers)

        if overlapping_writers:

            logger.warning(
                "Writer overlap detected: %s",
                len(overlapping_writers)
            )

    # ==================================================
    # 6. Positive and negative pair analysis
    # ==================================================

    def analyze_pair_statistics(self):

        logger.info("Calculating theoretical page pairs.")

        records = []

        for split, group in self.writer_df.groupby("Split"):

            counts = [
                int(value)
                for value in group["Sample_Count"]
            ]

            total_samples = sum(counts)

            positive_pairs = sum(
                n * (n - 1) // 2
                for n in counts
            )

            negative_pairs = (
                total_samples ** 2
                - sum(n ** 2 for n in counts)
            ) // 2

            ratio = (
                negative_pairs / positive_pairs
                if positive_pairs > 0
                else None
            )

            records.append({
                "Split": split,
                "Total_Writers": int(
                    group["Writer_ID"].nunique()
                ),
                "Total_Samples": total_samples,
                "Possible_Positive_Pairs": positive_pairs,
                "Possible_Negative_Pairs": negative_pairs,
                "Negative_to_Positive_Ratio": (
                    round(ratio, 2)
                    if ratio is not None
                    else None
                )
            })

        self.pair_df = pd.DataFrame(records)

        self.save_csv(
            self.pair_df,
            "positive_negative_pair_comparison.csv"
        )

        self.summary["page_pair_estimates"] = records

    # ==================================================
    # 7. Image dimensions and aspect ratios
    # ==================================================

    def analyze_image_dimensions(self):

        logger.info("Analyzing image dimensions.")

        valid_mask = (
            self.image_df["Is_Valid"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        )

        dimension_mask = (
            (self.image_df["Width"] > 0)
            & (self.image_df["Height"] > 0)
        )

        self.dimension_df = self.image_df.loc[
            valid_mask & dimension_mask
        ].copy()

        self.dimension_df["Aspect_Ratio"] = (
            self.dimension_df["Width"]
            / self.dimension_df["Height"]
        )

        self.dimension_df["Pixel_Area"] = (
            self.dimension_df["Width"]
            * self.dimension_df["Height"]
        )

        dimension_summary = (
            self.dimension_df
            .groupby("Category")[
                ["Width", "Height", "Pixel_Area"]
            ]
            .describe()
            .round(3)
        )

        aspect_ratio_summary = (
            self.dimension_df
            .groupby("Category")["Aspect_Ratio"]
            .describe()
            .round(3)
        )

        self.save_csv(
            dimension_summary,
            "image_dimension_summary.csv",
            index=True
        )

        self.save_csv(
            aspect_ratio_summary,
            "aspect_ratio_summary.csv",
            index=True
        )

        self.summary["valid_dimension_records"] = int(
            len(self.dimension_df)
        )

        self.summary["excluded_dimension_records"] = int(
            len(self.image_df) - len(self.dimension_df)
        )

        if self.config.generate_plots:

            for column in [
                "Width",
                "Height",
                "Aspect_Ratio"
            ]:

                self.plot_dimension_distribution(column)

    def plot_dimension_distribution(self, column):

        categories = sorted(
            self.dimension_df["Category"].unique()
        )

        if not categories:
            return

        fig, axes = plt.subplots(
            1,
            len(categories),
            figsize=(18, 5),
            squeeze=False
        )

        for ax, category in zip(
            axes.flatten(),
            categories
        ):

            values = self.dimension_df.loc[
                self.dimension_df["Category"] == category,
                column
            ]

            ax.hist(
                values,
                bins=40,
                edgecolor="black"
            )

            ax.set_title(
                f"{category.title()} - {column}"
            )

            ax.set_xlabel(column)
            ax.set_ylabel("Number of Images")

        fig.tight_layout()

        fig.savefig(
            self.config.plots_dir /
            f"{column.lower()}_distribution.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    # ==================================================
    # 8. Image properties
    # ==================================================

    def analyze_image_properties(self):

        logger.info("Analyzing image properties.")

        for column in [
            "Image_Format",
            "Color_Mode",
            "Channels"
        ]:

            distribution = (
                self.image_df[column]
                .value_counts(dropna=False)
                .rename("Image_Count")
                .reset_index()
            )

            self.save_csv(
                distribution,
                f"{column.lower()}_distribution.csv"
            )

        self.summary["format_counts"] = {
            str(key): int(value)
            for key, value in
            self.image_df["Image_Format"].value_counts().items()
        }

        self.summary["color_modes"] = {
            str(key): int(value)
            for key, value in
            self.image_df["Color_Mode"].value_counts().items()
        }

        color_channel_summary = pd.crosstab(
            self.image_df["Color_Mode"],
            self.image_df["Channels"]
        )

        self.save_csv(
            color_channel_summary,
            "color_channel_summary.csv",
            index=True
        )

    # ==================================================
    # 9. Training image sampling
    # ==================================================

    def sample_training_images(self):

        selected_images = self.dimension_df.loc[
            self.dimension_df["Split"]
            == self.config.analysis_split
        ]

        if selected_images.empty:

            raise ValueError(
                "No valid images found for analysis split."
            )

        sampled_groups = []

        for category, group in selected_images.groupby(
            "Category"
        ):

            sample = group.sample(
                n=min(
                    self.config.samples_per_category,
                    len(group)
                ),
                random_state=self.config.random_state
            )

            sampled_groups.append(sample)

        return pd.concat(
            sampled_groups,
            ignore_index=True
        )

    # ==================================================
    # 10. Pixel intensity and image quality
    # ==================================================

    def analyze_image_quality(self):

        logger.info("Analyzing sampled image quality.")

        sampled_images = self.sample_training_images()

        records = []
        errors = []

        for _, row in sampled_images.iterrows():

            try:

                with Image.open(row["Image_Path"]) as image:

                    gray = np.asarray(
                        image.convert("L")
                    )

                height, width = gray.shape

                mean_intensity = float(
                    np.mean(gray)
                )

                median_intensity = float(
                    np.median(gray)
                )

                contrast = float(
                    np.std(gray)
                )

                # Otsu threshold
                threshold, binary = cv2.threshold(
                    gray,
                    0,
                    255,
                    cv2.THRESH_BINARY_INV
                    + cv2.THRESH_OTSU
                )

                # Estimated foreground ratio
                ink_ratio = float(
                    np.mean(binary == 255)
                )

                background_ratio = 1.0 - ink_ratio

                # Grayscale entropy
                histogram = np.bincount(
                    gray.ravel(),
                    minlength=256
                )

                probabilities = (
                    histogram / histogram.sum()
                )

                probabilities = probabilities[
                    probabilities > 0
                ]

                entropy = float(
                    -np.sum(
                        probabilities
                        * np.log2(probabilities)
                    )
                )

                # Sharpness proxy
                sharpness = float(
                    cv2.Laplacian(
                        gray,
                        cv2.CV_64F
                    ).var()
                )

                small_image = (
                    width < self.config.min_image_width
                    or height < self.config.min_image_height
                )

                low_contrast = (
                    contrast < self.config.min_contrast
                )

                low_ink = (
                    ink_ratio < self.config.min_ink_ratio
                )

                high_ink = (
                    ink_ratio > self.config.max_ink_ratio
                )

                review_flag = bool(
                    small_image
                    or low_contrast
                    or low_ink
                    or high_ink
                )

                records.append({
                    "Split": row["Split"],
                    "Category": row["Category"],
                    "Image_Name": row["Image_Name"],
                    "Image_Path": row["Image_Path"],
                    "Width": width,
                    "Height": height,
                    "Mean_Intensity": round(
                        mean_intensity, 3
                    ),
                    "Median_Intensity": round(
                        median_intensity, 3
                    ),
                    "Contrast": round(contrast, 3),
                    "Min_Intensity": int(gray.min()),
                    "Max_Intensity": int(gray.max()),
                    "Otsu_Threshold": float(threshold),
                    "Ink_Ratio": round(ink_ratio, 6),
                    "Background_Ratio": round(
                        background_ratio, 6
                    ),
                    "Entropy": round(entropy, 4),
                    "Sharpness_Proxy": round(
                        sharpness, 4
                    ),
                    "Small_Image": bool(small_image),
                    "Low_Contrast": bool(low_contrast),
                    "Low_Ink": bool(low_ink),
                    "High_Ink": bool(high_ink),
                    "Review_Flag": review_flag
                })

            except Exception as error:

                errors.append({
                    "Image_Path": row["Image_Path"],
                    "Error": str(error)
                })

                logger.warning(
                    "Image quality analysis failed: %s",
                    row["Image_Path"]
                )

        error_df = pd.DataFrame(
            errors,
            columns=["Image_Path", "Error"]
        )

        self.save_csv(
            error_df,
            "image_quality_errors.csv"
        )

        self.quality_df = pd.DataFrame(records)

        if self.quality_df.empty:

            raise RuntimeError(
                "No images were successfully analyzed."
            )

        quality_summary = (
            self.quality_df
            .groupby("Category")[
                [
                    "Mean_Intensity",
                    "Contrast",
                    "Ink_Ratio",
                    "Entropy",
                    "Sharpness_Proxy"
                ]
            ]
            .agg(["mean", "median", "min", "max"])
            .round(4)
        )

        flagged_images = self.quality_df.loc[
            self.quality_df["Review_Flag"]
        ]

        self.save_csv(
            self.quality_df,
            "training_image_quality_sample.csv"
        )

        self.save_csv(
            quality_summary,
            "training_image_quality_summary.csv",
            index=True
        )

        self.save_csv(
            flagged_images,
            "training_image_quality_flags.csv"
        )

        self.summary["quality_sample_requested"] = int(
            len(sampled_images)
        )

        self.summary["quality_sample_size"] = int(
            len(self.quality_df)
        )

        self.summary["quality_review_flags"] = int(
            len(flagged_images)
        )

        self.summary["quality_read_errors"] = len(errors)

        self.summary["quality_flag_counts"] = {
            column: int(self.quality_df[column].sum())
            for column in [
                "Small_Image",
                "Low_Contrast",
                "Low_Ink",
                "High_Ink"
            ]
        }

        if self.config.generate_plots:

            self.plot_quality_distribution()

    def plot_quality_distribution(self):

        for column in [
            "Mean_Intensity",
            "Contrast",
            "Ink_Ratio",
            "Entropy"
        ]:

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            for category, group in self.quality_df.groupby(
                "Category"
            ):

                ax.hist(
                    group[column],
                    bins=30,
                    alpha=0.5,
                    label=category,
                    density=True
                )

            ax.set_title(
                f"Training Image Quality - {column}"
            )

            ax.set_xlabel(column)
            ax.set_ylabel("Density")
            ax.legend()

            fig.tight_layout()

            fig.savefig(
                self.config.plots_dir /
                f"quality_{column.lower()}.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

    # ==================================================
    # 11. XML annotation analysis
    # ==================================================

    def analyze_xml_annotations(self):

        logger.info("Analyzing XML annotations.")

        annotation_summary = (
            self.xml_df
            .groupby("Split")[
                [
                    "Text_Line_Count",
                    "Region_Count",
                    "Point_Count"
                ]
            ]
            .describe()
            .round(3)
        )

        self.save_csv(
            annotation_summary,
            "xml_annotation_statistics.csv",
            index=True
        )

        self.summary[
            "missing_original_xml_references"
        ] = int(
            self.xml_df["Image_Reference"].isna().sum()
        )

        self.summary[
            "missing_resolved_paths"
        ] = int(
            self.resolved_reference_df[
                "Resolved_Image_Path"
            ].isna().sum()
        )

        resolution_summary = (
            self.resolved_reference_df[
                "Resolution_Method"
            ]
            .value_counts(dropna=False)
            .rename("Count")
            .reset_index()
        )

        self.save_csv(
            resolution_summary,
            "xml_reference_resolution_summary.csv"
        )

        transcription_summary = pd.crosstab(
            self.xml_df["Split"],
            self.xml_df["Transcription_Available"]
        )

        self.save_csv(
            transcription_summary,
            "xml_transcription_summary.csv",
            index=True
        )

    # ==================================================
    # 12. XML and page dimension consistency
    # ==================================================

    def audit_page_mapping(self):

        logger.info("Auditing XML and page mapping.")

        pages = self.image_df.loc[
            self.image_df["Category"] == "pages",
            [
                "Split",
                "Image_Name",
                "Image_Path",
                "Width",
                "Height"
            ]
        ].copy()

        xml_metadata = self.xml_df[
            [
                "Split",
                "XML_File",
                "Image_Width",
                "Image_Height"
            ]
        ]

        mapping = self.resolved_reference_df.merge(
            xml_metadata,
            on=["Split", "XML_File"],
            how="left",
            validate="one_to_one"
        )

        mapping = mapping.merge(
            pages,
            left_on=[
                "Split",
                "Resolved_Image_Name"
            ],
            right_on=[
                "Split",
                "Image_Name"
            ],
            how="left",
            validate="many_to_one"
        )

        mapping["Dimensions_Available"] = (
            (mapping["Image_Width"] > 0)
            & (mapping["Image_Height"] > 0)
        )

        mapping["Dimension_Match"] = (
            mapping["Image_Width"].eq(mapping["Width"])
            & mapping["Image_Height"].eq(mapping["Height"])
        )

        mapping["Page_Found"] = (
            mapping["Image_Path"].notna()
        )

        self.save_csv(
            mapping,
            "xml_page_mapping_audit.csv"
        )

        self.summary["unmatched_page_records"] = int(
            (~mapping["Page_Found"]).sum()
        )

        self.summary["page_dimension_mismatches"] = int(
            (
                mapping["Dimensions_Available"]
                & mapping["Page_Found"]
                & ~mapping["Dimension_Match"]
            ).sum()
        )

        self.summary["page_dimensions_unavailable"] = int(
            (~mapping["Dimensions_Available"]).sum()
        )

    # ==================================================
    # 13. Writer identity and parent-page audit
    # ==================================================

    def audit_writer_identity(self):

        logger.info("Auditing writer identities.")

        identity_df = self.image_df[
            [
                "Split",
                "Category",
                "Image_Name",
                "Image_Path"
            ]
        ].copy()

        identity_df["Writer_ID"] = (
            identity_df["Image_Name"]
            .str.extract(r"^(\d+)-", expand=False)
            .astype("string")
            .str.lstrip("0")
            .replace("", "0")
        )

        identity_df["Parent_Page"] = (
            identity_df["Image_Name"]
            .str.extract(
                r"^(\d+-\d+)",
                expand=False
            )
        )

        identity_df["Duplicate_Path"] = (
            identity_df["Image_Path"]
            .duplicated(keep=False)
        )

        page_df = identity_df.loc[
            identity_df["Category"] == "pages"
        ].copy()

        page_keys = set(
            zip(
                page_df["Split"],
                page_df["Parent_Page"]
            )
        )

        identity_df["Parent_Page_Found"] = [
            bool(pd.notna(parent))
            and (split, parent) in page_keys

            for split, parent in zip(
                identity_df["Split"],
                identity_df["Parent_Page"]
            )
        ]

        self.save_csv(
            identity_df,
            "filename_identity_audit.csv"
        )

        page_writer_df = page_df[
            ["Split", "Image_Name", "Writer_ID"]
        ].rename(
            columns={
                "Writer_ID": "Writer_ID_Filename"
            }
        )

        writer_audit = self.resolved_reference_df.merge(
            page_writer_df,
            left_on=[
                "Split",
                "Resolved_Image_Name"
            ],
            right_on=[
                "Split",
                "Image_Name"
            ],
            how="left",
            validate="many_to_one"
        )

        writer_audit["Writer_Match"] = (
            writer_audit["Writer_ID"]
            .eq(writer_audit["Writer_ID_Filename"])
            .fillna(False)
        )

        self.save_csv(
            writer_audit,
            "page_writer_identity_audit.csv"
        )

        self.summary["missing_filename_writer_ids"] = int(
            identity_df["Writer_ID"].isna().sum()
        )

        self.summary["duplicate_path_records"] = int(
            identity_df["Duplicate_Path"].sum()
        )

        self.summary["missing_parent_page_records"] = int(
            (~identity_df["Parent_Page_Found"]).sum()
        )

        self.summary["page_writer_mismatches"] = int(
            (~writer_audit["Writer_Match"]).sum()
        )

        writer_category_counts = (
            identity_df
            .groupby([
                "Split",
                "Category",
                "Writer_ID"
            ])
            .size()
            .rename("Image_Count")
            .reset_index()
        )

        self.save_csv(
            writer_category_counts,
            "image_counts_per_writer_category.csv"
        )

    # ==================================================
    # 14. Candidate image unit comparison
    # ==================================================

    def analyze_image_unit_suitability(self):

        logger.info("Comparing candidate image units.")

        train_images = self.dimension_df.loc[
            self.dimension_df["Split"]
            == self.config.analysis_split
        ]

        unit_summary = (
            train_images
            .groupby("Category")
            .agg(
                Images=("Image_Name", "size"),
                Median_Width=("Width", "median"),
                Median_Height=("Height", "median"),
                Median_Aspect_Ratio=(
                    "Aspect_Ratio", "median"
                )
            )
            .round(3)
            .reset_index()
        )

        self.save_csv(
            unit_summary,
            "training_image_unit_comparison.csv"
        )

    # ==================================================
    # 15. Final EDA report
    # ==================================================

    def generate_eda_report(self):

        logger.info("Generating final EDA report.")

        self.summary["analysis_split"] = (
            self.config.analysis_split
        )

        self.summary["random_state"] = (
            self.config.random_state
        )

        self.summary["samples_per_category"] = (
            self.config.samples_per_category
        )

        self.summary["status"] = (
            "REQUIRES_MANUAL_REVIEW"
        )

        self.save_json(
            self.summary,
            "eda_report.json"
        )

        lines = [
            "# WriterLens - EDA Findings",
            "",
            "## Measured Results",
            ""
        ]

        for key, value in self.summary.items():

            lines.append(
                f"- {key}: {value}"
            )

        report_path = (
            self.config.observations_dir
            / "eda_findings.md"
        )

        report_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        logger.info(
            "EDA reports generated. Manual review pending."
        )

        return self.summary

    # ==================================================
    # 16. Execute complete automated EDA
    # ==================================================

    def run(self):

        logger.info("Starting automated EDA.")

        if self.config.samples_per_category <= 0:

            raise ValueError(
                "samples_per_category must be positive."
            )

        if self.config.analysis_split != "train":

            raise ValueError(
                "Detailed EDA must use the training split."
            )

        self.load_metadata()

        self.analyze_missing_values()

        self.analyze_dataset_distribution()

        self.analyze_writer_distribution()

        self.analyze_pair_statistics()

        self.analyze_image_dimensions()

        self.analyze_image_properties()

        self.analyze_image_quality()

        self.analyze_xml_annotations()

        self.audit_page_mapping()

        self.audit_writer_identity()

        self.analyze_image_unit_suitability()

        summary = self.generate_eda_report()

        logger.info("Automated EDA completed.")

        return summary
