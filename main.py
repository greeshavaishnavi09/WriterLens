from src.Handwriting_Verification_Using_Siamese_Neural_Networks.pipeline.stage_01_dataingestion import DataIngestionTrainingPipeline
from src.Handwriting_Verification_Using_Siamese_Neural_Networks.pipeline.stage_02_datavalidation import DataValidationTrainingPipeline
from src.Handwriting_Verification_Using_Siamese_Neural_Networks.pipeline.stage_03_eda import EDATrainingPipeline
from src.Handwriting_Verification_Using_Siamese_Neural_Networks.pipeline.stage_04_datatransformation import DataTransformationTrainingPipeline
from src.Handwriting_Verification_Using_Siamese_Neural_Networks.logging import logger



STAGE_NAME = "Data Ingestion Stage"

try:
    logger.info(f">>>>>> Stage {STAGE_NAME} Started <<<<<<")

    obj = DataIngestionTrainingPipeline()
    obj.main()

    logger.info(f">>>>>> Stage {STAGE_NAME} Completed <<<<<<")

except Exception as e:
    logger.exception(e)
    raise e


STAGE_NAME = "Data Validation Stage"

try:
    logger.info(f">>>>>> Stage {STAGE_NAME} Started <<<<<<")

    obj = DataValidationTrainingPipeline()
    obj.main()

    logger.info(f">>>>>> Stage {STAGE_NAME} Completed <<<<<<")

except Exception as e:
    logger.exception(e)
    raise e

STAGE_NAME = "Exploratory Data Analysis Stage"

try:

    logger.info(
        f">>>>>> Stage {STAGE_NAME} Started <<<<<<"
    )

    obj = EDATrainingPipeline()
    obj.main()

    logger.info(
        f">>>>>> Stage {STAGE_NAME} Completed <<<<<<"
    )

except Exception as e:

    logger.exception(e)
    raise

STAGE_NAME = " Data Transformation Stage"

try:

    logger.info(
        f">>>>>> Stage {STAGE_NAME} Started <<<<<<"
    )

    obj = DataTransformationTrainingPipeline()
    obj.main()

    logger.info(
        f">>>>>> Stage {STAGE_NAME} Completed <<<<<<"
    )

except Exception as e:

    logger.exception(e)
    raise


