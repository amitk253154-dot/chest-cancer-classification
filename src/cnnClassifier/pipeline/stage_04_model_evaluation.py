
from pathlib import Path

from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.model_evaluation import Evaluation
from cnnClassifier import logger


STAGE_NAME = "Model Evaluation"


class ModelEvaluationPipeline:

    def __init__(self):
        pass

    def main(self):

        # Load configuration
        config = ConfigurationManager()

        # Get training configuration
        training_config = config.get_training_config()

        # =====================================
        # PHASE 1 EVALUATION
        # =====================================

        logger.info("========== PHASE 1 EVALUATION STARTED ==========")

        evaluation_config_phase1 = config.get_evaluation_config(
            model_path=training_config.trained_model_path,
            phase="Phase1",
            output_dir=Path("artifacts/evaluation/phase1")
        )

        evaluation_phase1 = Evaluation(
            config=evaluation_config_phase1
        )

        evaluation_phase1.initiate_evaluation()

        logger.info("========== PHASE 1 EVALUATION COMPLETED ==========")

        # =====================================
        # PHASE 2 EVALUATION
        # =====================================

        logger.info("========== PHASE 2 EVALUATION STARTED ==========")

        evaluation_config_phase2 = config.get_evaluation_config(
            model_path=training_config.phase2_model_path,
            phase="Phase2",
            output_dir=Path("artifacts/evaluation/phase2")
        )

        evaluation_phase2 = Evaluation(
            config=evaluation_config_phase2
        )

        evaluation_phase2.initiate_evaluation()

        logger.info("========== PHASE 2 EVALUATION COMPLETED ==========")

        # =====================================
        # COMPARE BOTH MODELS
        # =====================================

        print("\n========== PHASE 1 VS PHASE 2 ==========")

        print("\nPhase 1 Results:")
        for metric, value in evaluation_phase1.scores.items():
            print(f"{metric}: {value:.4f}")

        print("\nPhase 2 Results:")
        for metric, value in evaluation_phase2.scores.items():
            print(f"{metric}: {value:.4f}")

        print("\nModel evaluation completed successfully!")


if __name__ == '__main__':

    try:

        logger.info("*******************")
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

        obj = ModelEvaluationPipeline()
        obj.main()

        logger.info(
            f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x"
        )

    except Exception as e:

        logger.exception(e)
        raise e
