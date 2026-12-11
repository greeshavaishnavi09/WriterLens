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