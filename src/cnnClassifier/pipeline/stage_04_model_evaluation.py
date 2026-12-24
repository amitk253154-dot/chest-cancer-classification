
from pathlib import Path

from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.model_evaluation import Evaluation
from cnnClassifier import logger



from pathlib import Path

from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.model_evaluation import Evaluation
from cnnClassifier import logger


STAGE_NAME = "Model Evaluation"


class ModelEvaluationPipeline:

    def __init__(self):
        pass

    def main(self):

        config = ConfigurationManager()

        training_config = config.get_training_config()

        # ==========================================
        # PHASE 1 - VALIDATION EVALUATION
        # ==========================================

        print("\n========== PHASE 1 VALIDATION ==========")

        evaluation_config_phase1 = config.get_evaluation_config(
            model_path=training_config.trained_model_path,
            phase="Phase1",
            dataset_name="validation",
            output_dir=Path(
                "artifacts/evaluation/phase1"
            )
        )

        evaluation_phase1 = Evaluation(
            config=evaluation_config_phase1
        )

        phase1_scores = (
            evaluation_phase1.initiate_evaluation()
        )

        # ==========================================
        # PHASE 2 - VALIDATION EVALUATION
        # ==========================================

        print("\n========== PHASE 2 VALIDATION ==========")

        evaluation_config_phase2 = config.get_evaluation_config(
            model_path=training_config.phase2_model_path,
            phase="Phase2",
            dataset_name="validation",
            output_dir=Path(
                "artifacts/evaluation/phase2"
            )
        )

        evaluation_phase2 = Evaluation(
            config=evaluation_config_phase2
        )

        phase2_scores = (
            evaluation_phase2.initiate_evaluation()
        )

        # ==========================================
        # PHASE 2 - FINAL TEST EVALUATION
        # ==========================================

        print("\n========== PHASE 2 FINAL TEST ==========")

        evaluation_config_test = config.get_evaluation_config(
            model_path=training_config.phase2_model_path,
            phase="Phase2",
            dataset_name="test",
            output_dir=Path(
                "artifacts/evaluation/final_test"
            )
        )

        evaluation_test = Evaluation(
            config=evaluation_config_test
        )

        test_scores = (
            evaluation_test.initiate_evaluation()
        )

        # ==========================================
        # COMPARISON
        # ==========================================

        print("\n========== VALIDATION COMPARISON ==========")

        print("\nPhase 1:")

        for metric, value in phase1_scores.items():
            print(f"{metric}: {value:.4f}")

        print("\nPhase 2:")

        for metric, value in phase2_scores.items():
            print(f"{metric}: {value:.4f}")

        print("\n========== FINAL TEST RESULTS ==========")

        for metric, value in test_scores.items():
            print(f"{metric}: {value:.4f}")


if __name__ == "__main__":

    try:

        logger.info(
            f">>>>>> stage {STAGE_NAME} started <<<<<<"
        )

        obj = ModelEvaluationPipeline()

        obj.main()

        logger.info(
            f">>>>>> stage {STAGE_NAME} completed <<<<<<"
        )

    except Exception as e:

        logger.exception(e)

        raise e
