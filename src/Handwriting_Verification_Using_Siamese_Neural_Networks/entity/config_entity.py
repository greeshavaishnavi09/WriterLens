from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:

    root_dir: Path
    dataset_name: str
    data_source: Path
    dataset_dir: Path
    train_dir: Path
    test_dir: Path
    image_types: tuple
    annotation_dir: str


from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataValidationConfig:

    root_dir: Path

    ingestion_dir: Path

    inventory_file: Path

    image_inspection_file: Path

    xml_inspection_file: Path

    validation_report_path: Path

    writer_statistics_path: Path

    image_reference_errors_path: Path

    validation_summary_path: Path

    strict_mode: bool

    fail_on_missing_reference: bool

    fail_on_missing_writer_id: bool

    fail_on_duplicate_reference: bool

    check_writer_split_overlap: bool




@dataclass(frozen=True)
class EDAConfig:

    root_dir: Path
    ingestion_dir: Path
    validation_dir: Path

    reports_dir: Path
    plots_dir: Path
    observations_dir: Path

    inventory_file: Path
    image_inspection_file: Path
    xml_inspection_file: Path
    writer_statistics_file: Path
    resolved_references_file: Path

    random_state: int
    samples_per_category: int
    analysis_split: str

    min_image_width: int
    min_image_height: int
    min_ink_ratio: float
    max_ink_ratio: float
    min_contrast: float

    generate_plots: bool


# entity

from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataTransformationConfig:

    # Root directory
    root_dir: Path

    # Input artifact directories
    ingestion_dir: Path
    validation_dir: Path
    eda_dir: Path

    # Input artifact files
    image_inspection_file: Path
    xml_inspection_file: Path
    resolved_reference_file: Path
    writer_statistics_file: Path

    filename_identity_file: Path
    page_writer_identity_file: Path
    quality_sample_file: Path
    eda_report_file: Path

    # Output artifact directories
    reports_dir: Path
    plots_dir: Path
    samples_dir: Path

    # Processed dataset directories
    processed_data_dir: Path

    train_dir: Path
    validation_data_dir: Path
    test_dir: Path

    # Output metadata files
    train_metadata_file: Path
    validation_metadata_file: Path
    test_metadata_file: Path

    # Output report files
    preprocessing_summary_file: Path
    dataset_split_summary_file: Path
    writer_split_audit_file: Path
    image_processing_errors_file: Path
    excluded_images_file: Path
    normalization_statistics_file: Path
    processed_image_manifest_file: Path

    # Reproducibility
    random_seed: int

    # Transformation parameter groups
    dataset: dict
    image: dict
    quality: dict
    grayscale: dict
    noise_reduction: dict
    contrast_enhancement: dict
    thresholding: dict
    morphology: dict
    foreground_cropping: dict
    deskewing: dict
    normalization: dict
    augmentation: dict
    processing: dict
    validation: dict