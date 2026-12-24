
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from cnnClassifier.constants import *
from cnnClassifier.utils.common import read_yaml, create_directories

from cnnClassifier.entity.config_entity import (
    DataIngestionConfig,
    PrepareBaseModelConfig,
    TrainingConfig,
    EvaluationConfig
)


class ConfigurationManager:

    def __init__(
        self,
        config_filepath=CONFIG_FILE_PATH,
        params_filepath=PARAMS_FILE_PATH
    ):

        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)

        create_directories([self.config.artifacts_root])

    # ---------------- DATA INGESTION CONFIG ----------------

    def get_data_ingestion_config(self) -> DataIngestionConfig:

        config = self.config.data_ingestion

        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            root_dir=config.root_dir,
            source_URL=config.source_URL,
            local_data_file=config.local_data_file,
            unzip_dir=config.unzip_dir
        )

        return data_ingestion_config

    # ---------------- PREPARE BASE MODEL CONFIG ----------------

    def get_prepare_base_model_config(self) -> PrepareBaseModelConfig:

        config = self.config.prepare_base_model

        create_directories([config.root_dir])

        prepare_base_model_config = PrepareBaseModelConfig(
            root_dir=Path(config.root_dir),
            base_model_path=Path(config.base_model_path),
            updated_base_model_path=Path(config.updated_base_model_path),
            params_image_size=self.params.IMAGE_SIZE,
            params_learning_rate=self.params.LEARNING_RATE,
            params_include_top=self.params.INCLUDE_TOP,
            params_weights=self.params.WEIGHTS,
            params_classes=self.params.CLASSES
        )

        return prepare_base_model_config

    # ---------------- TRAINING CONFIG ----------------

    def get_training_config(self) -> TrainingConfig:

        training = self.config.training

        prepare_base_model = self.config.prepare_base_model

        params = self.params

        data_dir = os.path.join(
            self.config.data_ingestion.unzip_dir,
            "Data"
        )

        training_data = os.path.join(
            data_dir,
            "train"
        )

        validation_data = os.path.join(
            data_dir,
            "valid"
        )

        test_data = os.path.join(
            data_dir,
            "test"
        )

        create_directories([
            Path(training.root_dir)
        ])

        training_config = TrainingConfig(

            root_dir=Path(
                training.root_dir
            ),

            # Phase 1 model
            trained_model_path=Path(
                training.trained_model_path
            ),

            # Phase 2 model
            phase2_model_path=Path(
                training.phase2_model_path
            ),

            updated_base_model_path=Path(
                prepare_base_model.updated_base_model_path
            ),

            training_data=Path(
                training_data
            ),

            validation_data=Path(
                validation_data
            ),

            test_data=Path(
                test_data
            ),

            params_epochs=params.EPOCHS,

            params_batch_size=params.BATCH_SIZE,

            params_is_augmentation=params.AUGMENTATION,

            params_image_size=params.IMAGE_SIZE
        )

        return training_config

    # ---------------- EVALUATION CONFIG ----------------

    
    def get_evaluation_config(
        self,
        model_path: Path,
        phase: str,
        dataset_name: str,
        output_dir: Path
    ) -> EvaluationConfig:
    
        training_config = self.get_training_config()
    
        if dataset_name == "validation":
            evaluation_data = training_config.validation_data
    
        elif dataset_name == "test":
            evaluation_data = training_config.test_data
    
        else:
            raise ValueError(
                f"Unsupported evaluation dataset: {dataset_name}"
            )
    
        eval_config = EvaluationConfig(
            path_of_model=Path(model_path),
            evaluation_data=Path(evaluation_data),
            all_params=self.params,
            mlflow_uri=os.getenv(
                "MLFLOW_TRACKING_URI",
                "file:./mlruns"
            ),
            params_image_size=self.params.IMAGE_SIZE,
            params_batch_size=self.params.BATCH_SIZE,
            phase=phase,
            dataset_name=dataset_name,
            output_dir=Path(output_dir),
            learning_rate=float(self.params.LEARNING_RATE)
        )
    
        create_directories([eval_config.output_dir])
    
        return eval_config

