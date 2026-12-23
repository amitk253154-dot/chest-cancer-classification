
from cnnClassifier import logger

# Pipeline imports
from cnnClassifier.pipeline.stage_01_data_ingestion import (
    DataIngestionTrainingPipeline
)

from cnnClassifier.pipeline.stage_02_prepare_base_model import (
    PrepareBaseModelTrainingPipeline
)

from cnnClassifier.pipeline.stage_03_model_trainer import (
    ModelTrainingPipeline
)

from cnnClassifier.pipeline.stage_05_model_finetuning import (
    ModelFineTuningPipeline
)

from cnnClassifier.pipeline.stage_04_model_evaluation import (
    ModelEvaluationPipeline
)


# ==========================================
# STAGE 1: DATA INGESTION
# ==========================================

STAGE_NAME = "Data Ingestion"

try:
    logger.info("*******************")
    logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

    obj = DataIngestionTrainingPipeline()
    obj.main()

    logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

except Exception as e:
    logger.exception(e)
    raise e


# ==========================================
# STAGE 2: PREPARE BASE MODEL
# ==========================================

STAGE_NAME = "Prepare Base Model"

try:
    logger.info("*******************")
    logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

    prepare_base_model = PrepareBaseModelTrainingPipeline()
    prepare_base_model.main()

    logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

except Exception as e:
    logger.exception(e)
    raise e


# ==========================================
# STAGE 3: PHASE 1 MODEL TRAINING
# ==========================================

STAGE_NAME = "Phase 1 Model Training"

try:
    logger.info("*******************")
    logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

    model_trainer = ModelTrainingPipeline()
    model_trainer.main()

    logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

except Exception as e:
    logger.exception(e)
    raise e


# ==========================================
# STAGE 4: PHASE 2 FINE TUNING
# ==========================================

STAGE_NAME = "Phase 2 Fine Tuning"

try:
    logger.info("*******************")
    logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

    fine_tuning = ModelFineTuningPipeline()
    fine_tuning.main()

    logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

except Exception as e:
    logger.exception(e)
    raise e


# ==========================================
# STAGE 5: MODEL EVALUATION
# ==========================================

STAGE_NAME = "Model Evaluation"

try:
    logger.info("*******************")
    logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

    evaluation_pipeline = ModelEvaluationPipeline()
    evaluation_pipeline.main()

    logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")

except Exception as e:
    logger.exception(e)
    raise e


# ==========================================
# ALL PIPELINES COMPLETED
# ==========================================

logger.info("ALL PIPELINES EXECUTED SUCCESSFULLY!")
