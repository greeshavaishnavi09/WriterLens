from Handwriting_Verification_Using_Siamese_Neural_Networks.config.configuration import ConfigurationManager

from Handwriting_Verification_Using_Siamese_Neural_Networks.logging import logger

from Handwriting_Verification_Using_Siamese_Neural_Networks.components.data_transformation import DataTransformation

# Pipeline

class DataTransformationTrainingPipeline:

    def __init__(self):

        pass


    def main(self):

        try:

            logger.info(
                ">>>>>> Data Transformation Stage Started <<<<<<"
            )

            print(
                "\n--- STARTING DATA TRANSFORMATION PIPELINE ---"
            )

            # Step 1: Initialize Configuration Manager

            config = ConfigurationManager()

            # Step 2: Load Data Transformation configuration

            data_transformation_config = (
                config.get_data_transformation_config()
            )

            # Step 3: Initialize Data Transformation component

            data_transformation = DataTransformation(
                config=data_transformation_config
            )

            # Step 4: Execute Data Transformation

            results = (
                data_transformation.transform_data()
            )

            status = results["status"]

            logger.info(f">>>>>> Data Transformation Stage: {status} <<<<<<")

            print(f"\n--- DATA TRANSFORMATION PIPELINE: {status} ---")
            print(f"Verified Images: {results['total_processed_images']}")
            print(f"Expected Images: {results['expected_images']}")
            print(f"Remaining Images: {results['remaining_images']}")
            print(f"Excluded Images: {results['excluded_images']}")
            print(f"Processing Errors: {results['processing_errors']}")
            print(f"Writer Overlap: {results['writer_overlap']}")

            for key, value in results["run_counts"].items():
                print(f"{key}: {value}")

            if status == "PAUSED":
                print("\nCheckpoint saved. Run only the last cell again to continue.")
            elif status == "REQUIRES_REVIEW":
                print("\nReview image_processing_errors.csv, then resume.")
            elif status == "COMPLETED":
                print("\nAll images verified. Final metadata and reports saved.")

            return results

        except Exception:

            logger.exception(
                "Data Transformation Pipeline failed."
            )

            print(
                "\n--- DATA TRANSFORMATION PIPELINE FAILED ---"
            )

            raise