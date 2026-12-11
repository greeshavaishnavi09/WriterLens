from Handwriting_Verification_Using_Siamese_Neural_Networks.constant import CONFIG_FILE_PATH,PARAMS_FILE_PATH,PROJECT_ROOT
from Handwriting_Verification_Using_Siamese_Neural_Networks.constant import *
from Handwriting_Verification_Using_Siamese_Neural_Networks.utils.common import read_yaml,create_directories
from Handwriting_Verification_Using_Siamese_Neural_Networks.entity.config_entity import DataIngestionConfig
from Handwriting_Verification_Using_Siamese_Neural_Networks.entity.config_entity import DataValidationConfig
from Handwriting_Verification_Using_Siamese_Neural_Networks.entity.config_entity import EDAConfig


# CONFIGURATION MANAGER

class ConfigurationManager:

    def __init__(
        self,
        config_filepath=CONFIG_FILE_PATH,
        params_filepath=PARAMS_FILE_PATH,
    ):

        # Read YAML configuration.
        self.config = read_yaml(config_filepath)

        # Read experiment parameters.
        self.params = read_yaml(params_filepath)

        # Create artifacts root directory.
        create_directories([PROJECT_ROOT / self.config.artifacts_root])


    # DATA INGESTION CONFIGURATION
    

    def get_data_ingestion_config(self) -> DataIngestionConfig:

        config = self.config.data_ingestion

        # Resolve dataset source path.
        data_source = PROJECT_ROOT / config.data_source

        if not data_source.exists():
            raise FileNotFoundError(f"Dataset source not found: {data_source}")

        # Locate the extracted CVL dataset directory.
        dataset_candidates = [
            path.parent
            for path in data_source.rglob("trainset")
            if path.is_dir()
            and (path.parent / "testset").is_dir()
        ]

        if len(dataset_candidates) != 1:
            raise ValueError(
                f"Expected exactly one CVL dataset folder, "
                f"but found: {dataset_candidates}"
            )

        dataset_dir = dataset_candidates[0]

        train_dir = dataset_dir / config.train_dir
        test_dir = dataset_dir / config.test_dir

        # Create ingestion artifact directory.
        root_dir = PROJECT_ROOT / config.root_dir

        create_directories([root_dir])

        # Create configuration entity.
        data_ingestion_config = DataIngestionConfig(
            root_dir=root_dir,
            dataset_name=config.dataset_name,
            data_source=data_source,
            dataset_dir=dataset_dir,
            train_dir=train_dir,
            test_dir=test_dir,
            image_types=tuple(config.image_types),
            annotation_dir=config.annotation_dir,
        )

        return data_ingestion_config


    def get_data_validation_config(self) -> DataValidationConfig:

        config = self.config.data_validation

        # Resolve ingestion artifact directory.
        ingestion_dir = (PROJECT_ROOT / config.ingestion_dir)

        if not ingestion_dir.exists():

            raise FileNotFoundError(
                f"Ingestion directory not found: {ingestion_dir}"
            )

        if not ingestion_dir.is_dir():

            raise NotADirectoryError(
                f"Ingestion path is not a directory: {ingestion_dir}"
            )

        # Resolve ingestion report files.
        inventory_file = (ingestion_dir / config.inventory_file)

        image_inspection_file = (ingestion_dir / config.image_inspection_file)

        xml_inspection_file = (ingestion_dir / config.xml_inspection_file)

        required_files = [
            inventory_file,
            image_inspection_file,
            xml_inspection_file,
        ]

        for file_path in required_files:

            if not file_path.exists():

                raise FileNotFoundError(f"Required ingestion report not found: {file_path}")

            if not file_path.is_file():

                raise ValueError(f"Expected a file: {file_path}")

        # Create validation artifact directory.
        root_dir = PROJECT_ROOT / config.root_dir

        create_directories([root_dir])

        # Define output paths.
        data_validation_config = DataValidationConfig(

            root_dir=root_dir,

            ingestion_dir=ingestion_dir,

            inventory_file=inventory_file,

            image_inspection_file=image_inspection_file,

            xml_inspection_file=xml_inspection_file,

            validation_report_path=(root_dir / "validation_report.json"),

            writer_statistics_path=(root_dir / "writer_statistics.csv"),

            image_reference_errors_path=(root_dir / "image_reference_errors.csv"),

            validation_summary_path=(root_dir / "validation_summary.json"),

            strict_mode=bool(config.strict_mode),

            fail_on_missing_reference=bool(config.fail_on_missing_reference),

            fail_on_missing_writer_id=bool(config.fail_on_missing_writer_id),

            fail_on_duplicate_reference=bool(config.fail_on_duplicate_reference),

            check_writer_split_overlap=bool(config.check_writer_split_overlap),

        )

        return data_validation_config

    def get_eda_config(self) -> EDAConfig:

        config = self.config.eda

        root_dir = Path(config.root_dir)
        ingestion_dir = Path(config.ingestion_dir)
        validation_dir = Path(config.validation_dir)

        reports_dir = Path(config.reports_dir)
        plots_dir = Path(config.plots_dir)
        observations_dir = Path(config.observations_dir)

        # Create output directories
        for directory in [
            root_dir,
            reports_dir,
            plots_dir,
            observations_dir
        ]:
            directory.mkdir(
                parents=True,
                exist_ok=True
            )

        # Define input artifact paths
        inventory_file = (
            ingestion_dir / config.inventory_file
        )

        image_inspection_file = (
            ingestion_dir / config.image_inspection_file
        )

        xml_inspection_file = (
            ingestion_dir / config.xml_inspection_file
        )

        writer_statistics_file = (
            validation_dir / config.writer_statistics_file
        )

        resolved_references_file = (
            validation_dir / config.resolved_references_file
        )

        # Verify that required artifacts exist
        required_files = [
            inventory_file,
            image_inspection_file,
            xml_inspection_file,
            writer_statistics_file,
            resolved_references_file
        ]

        for file_path in required_files:

            if not file_path.is_file():

                raise FileNotFoundError(
                    f"Required EDA input not found: {file_path}"
                )

        eda_config = EDAConfig(

            root_dir=root_dir,
            ingestion_dir=ingestion_dir,
            validation_dir=validation_dir,

            reports_dir=reports_dir,
            plots_dir=plots_dir,
            observations_dir=observations_dir,

            inventory_file=inventory_file,
            image_inspection_file=image_inspection_file,
            xml_inspection_file=xml_inspection_file,
            writer_statistics_file=writer_statistics_file,
            resolved_references_file=resolved_references_file,

            random_state=int(config.random_state),

            samples_per_category=int(
                config.samples_per_category
            ),

            analysis_split=str(config.analysis_split),

            min_image_width=int(config.min_image_width),
            min_image_height=int(config.min_image_height),

            min_ink_ratio=float(config.min_ink_ratio),
            max_ink_ratio=float(config.max_ink_ratio),
            min_contrast=float(config.min_contrast),

            generate_plots=bool(config.generate_plots)
        )

        return eda_config

