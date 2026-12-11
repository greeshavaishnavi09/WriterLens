from Handwriting_Verification_Using_Siamese_Neural_Networks.config.configuration import ConfigurationManager

from Handwriting_Verification_Using_Siamese_Neural_Networks.logging import logger

from Handwriting_Verification_Using_Siamese_Neural_Networks.components.eda import ExploratoryDataAnalysis


class EDATrainingPipeline:

    def __init__(self):
        pass

    def main(self):

        try:

            print("\n--- STARTING EDA PIPELINE ---")

            logger.info("Initializing EDA Pipeline.")

            # Step 1: Load project configuration.
            config = ConfigurationManager()

            # Step 2: Get EDA configuration.
            eda_config = config.get_eda_config()

            # Step 3: Initialize EDA component.
            eda = ExploratoryDataAnalysis(
                config=eda_config
            )

            # Step 4: Execute EDA.
            results = eda.run()

            logger.info(
                "EDA Pipeline completed successfully."
            )

            print("\n--- EDA PIPELINE COMPLETED ---")

            print(f"\nEDA Status: {results['status']}")

            print(f"Total Images: {results['image_records']}")

            print(f"Total XML Records: {results['xml_records']}")

            print(f"Unique Writers: {results['unique_writers']}")

            print(f"Training Writers: {results['train_writers']}")

            print(f"Testing Writers: {results['test_writers']}")

            print(f"Overlapping Writers: {results['writer_overlap']}")

            print(f"Quality Sample Size: {results['quality_sample_size']}")

            print(f"Quality Review Flags: {results['quality_review_flags']}")

            print(f"Quality Read Errors: {results['quality_read_errors']}")

            return results

        except Exception:

            logger.exception("EDA Pipeline failed.")

            print("\n--- EDA PIPELINE FAILED ---")

            raise