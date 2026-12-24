
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import mlflow
import matplotlib.pyplot as plt


import json
import mlflow
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from cnnClassifier.entity.config_entity import EvaluationConfig


class Evaluation:

    def __init__(self, config: EvaluationConfig):
        self.config = config

    # --------------------------------------------------
    # 1. Load evaluation dataset
    # --------------------------------------------------

    def get_evaluation_generator(self):

        datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=tf.keras.applications.vgg16.preprocess_input
        )

        self.evaluation_generator = datagenerator.flow_from_directory(
            directory=str(self.config.evaluation_data),
            target_size=tuple(self.config.params_image_size[:2]),
            batch_size=self.config.params_batch_size,
            class_mode="categorical",
            shuffle=False
        )

        print(
            f"{self.config.dataset_name} classes:",
            self.evaluation_generator.class_indices
        )

    # --------------------------------------------------
    # 2. Load model
    # --------------------------------------------------

    def load_model(self):

        self.model = tf.keras.models.load_model(
            self.config.path_of_model,
            compile=False
        )

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.config.learning_rate
            ),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

    # --------------------------------------------------
    # 3. Evaluate model
    # --------------------------------------------------

    def evaluate_model(self):

        loss, keras_accuracy = self.model.evaluate(
            self.evaluation_generator,
            verbose=1
        )

        predictions = self.model.predict(
            self.evaluation_generator,
            verbose=1
        )

        y_pred = np.argmax(predictions, axis=1)
        y_true = self.evaluation_generator.classes

        self.class_names = list(
            self.evaluation_generator.class_indices.keys()
        )

        self.scores = {
            "loss": float(loss),
            "keras_accuracy": float(keras_accuracy),
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),
            "weighted_precision": float(
                precision_score(
                    y_true, y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            "weighted_recall": float(
                recall_score(
                    y_true, y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_true, y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_true, y_pred,
                    average="macro",
                    zero_division=0
                )
            )
        }

        self.report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(self.class_names))),
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )

        self.report_text = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(self.class_names))),
            target_names=self.class_names,
            zero_division=0
        )

        self.cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(self.class_names)))
        )

        print("\nClassification Report:")
        print(self.report_text)

    # --------------------------------------------------
    # 4. Save evaluation results
    # --------------------------------------------------

    def save_results(self):

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / "scores.json", "w") as file:
            json.dump(self.scores, file, indent=4)

        with open(
            output_dir / "classification_report.json", "w"
        ) as file:
            json.dump(self.report, file, indent=4)

        disp = ConfusionMatrixDisplay(
            confusion_matrix=self.cm,
            display_labels=self.class_names
        )

        fig, ax = plt.subplots(figsize=(12, 10))

        disp.plot(
            cmap="Blues",
            xticks_rotation=45,
            ax=ax
        )

        plt.title(
            f"{self.config.phase} - "
            f"{self.config.dataset_name} Confusion Matrix"
        )

        plt.tight_layout()

        plt.savefig(
            output_dir / "confusion_matrix.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    # --------------------------------------------------
    # 5. Log results into MLflow
    # --------------------------------------------------

    def log_into_mlflow(self):

        mlflow.set_tracking_uri(self.config.mlflow_uri)

        mlflow.set_experiment(
            "Chest-Cancer-Classification"
        )

        with mlflow.start_run(
            run_name=(
                f"{self.config.phase}-"
                f"{self.config.dataset_name}-Evaluation"
            )
        ):

            mlflow.log_param(
                "model_phase", self.config.phase
            )

            mlflow.log_param(
                "dataset", self.config.dataset_name
            )

            mlflow.log_param(
                "model_path", str(self.config.path_of_model)
            )

            mlflow.log_param(
                "image_size",
                str(self.config.params_image_size)
            )

            mlflow.log_param(
                "batch_size",
                self.config.params_batch_size
            )

            mlflow.log_metrics(self.scores)

            mlflow.log_artifacts(
                str(self.config.output_dir)
            )

    # --------------------------------------------------
    # 6. Complete evaluation pipeline
    # --------------------------------------------------

    def initiate_evaluation(self):

        print(
            f"\nStarting {self.config.phase} "
            f"evaluation on {self.config.dataset_name} dataset"
        )

        self.get_evaluation_generator()

        self.load_model()

        self.evaluate_model()

        self.save_results()

        self.log_into_mlflow()

        print("\nEvaluation completed successfully!")

        print("\nFinal Scores:")

        for metric, value in self.scores.items():
            print(f"{metric}: {value:.4f}")

        return self.scores
