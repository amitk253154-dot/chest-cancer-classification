
from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.model_trainer import Training
from cnnClassifier import logger


STAGE_NAME = "Model Fine Tuning"


class ModelFineTuningPipeline:

    def __init__(self):
        pass

    def main(self):

        config = ConfigurationManager()

        training_config = config.get_training_config()

        training = Training(
            config=training_config
        )

        # Prepare train and validation generators
        training.train_valid_generator()

        # Start Phase 2
        training.fine_tune()


if __name__ == '__main__':

    try:

        logger.info("*******************")

        logger.info(
            f">>>>>> stage {STAGE_NAME} started <<<<<<"
        )

        obj = ModelFineTuningPipeline()

        obj.main()

        logger.info(
            f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x"
        )

    except Exception as e:

        logger.exception(e)

        raise e
