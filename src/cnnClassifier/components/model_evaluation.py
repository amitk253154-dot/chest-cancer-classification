
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import mlflow
import matplotlib.pyplot as plt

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

    # ==========================================
    # VALIDATION DATA GENERATOR
    # ==========================================

    def get_validation_generator(self):

        datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=tf.keras.applications.vgg16.preprocess_input
        )

        self.valid_generator = datagenerator.flow_from_directory(
            directory=self.config.validation_data,
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            class_mode="categorical",
            shuffle=False,
            interpolation="bilinear"
        )

        print("\nValidation classes:")
        print(self.valid_generator.class_indices)

    # ==========================================
    # LOAD MODEL
    # ==========================================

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

        print("\nModel loaded successfully!")
        self.model.summary()

    # ==========================================
    # EVALUATE MODEL
    # ==========================================

    def evaluate_model(self):

        # Evaluate loss and accuracy
        evaluation_results = self.model.evaluate(
            self.valid_generator,
            verbose=1
        )

        loss = float(evaluation_results[0])
        keras_accuracy = float(evaluation_results[1])

        # Predict validation images
        self.valid_generator.reset()

        predictions = self.model.predict(
            self.valid_generator,
            verbose=1
        )

        predicted_classes = np.argmax(predictions, axis=1)
        actual_classes = self.valid_generator.classes

        # Class names in the correct index order
        class_names = [
            name for name, index in sorted(
                self.valid_generator.class_indices.items(),
                key=lambda item: item[1]
            )
        ]

        # Calculate classification metrics
        accuracy = accuracy_score(
            actual_classes,
            predicted_classes
        )

        precision = precision_score(
            actual_classes,
            predicted_classes,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            actual_classes,
            predicted_classes,
            average="weighted",
            zero_division=0
        )

        weighted_f1 = f1_score(
            actual_classes,
            predicted_classes,
            average="weighted",
            zero_division=0
        )

        macro_f1 = f1_score(
            actual_classes,
            predicted_classes,
            average="macro",
            zero_division=0
        )

        # Store all metrics
        self.scores = {
            "loss": loss,
            "keras_accuracy": keras_accuracy,
            "accuracy": float(accuracy),
            "weighted_precision": float(precision),
            "weighted_recall": float(recall),
            "weighted_f1": float(weighted_f1),
            "macro_f1": float(macro_f1)
        }

        # Classification report
        self.classification_report_dict = classification_report(
            actual_classes,
            predicted_classes,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        self.classification_report_text = classification_report(
            actual_classes,
            predicted_classes,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )

        # Confusion matrix
        self.confusion_matrix = confusion_matrix(
            actual_classes,
            predicted_classes,
            labels=list(range(len(class_names)))
        )

        print("\n========== EVALUATION RESULTS ==========")

        for metric, value in self.scores.items():
            print(f"{metric}: {value:.4f}")

        print("\n========== CLASSIFICATION REPORT ==========")
        print(self.classification_report_text)

        print("\n========== CONFUSION MATRIX ==========")
        print(self.confusion_matrix)

    # ==========================================
    # SAVE EVALUATION RESULTS
    # ==========================================

    def save_results(self):

        self.config.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save scores
        scores_path = self.config.output_dir / "scores.json"

        with open(scores_path, "w") as file:
            json.dump(self.scores, file, indent=4)

        # Save classification report
        report_path = (
            self.config.output_dir / "classification_report.json"
        )

        with open(report_path, "w") as file:
            json.dump(
                self.classification_report_dict,
                file,
                indent=4
            )

        # Save confusion matrix
        confusion_path = (
            self.config.output_dir / "confusion_matrix.png"
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=self.confusion_matrix,
            display_labels=[
                name.replace("_", " ") for name in
                [
                    name for name, index in sorted(
                        self.valid_generator.class_indices.items(),
                        key=lambda item: item[1]
                    )
                ]
            ]
        )

        fig, ax = plt.subplots(figsize=(12, 10))

        display.plot(
            ax=ax,
            xticks_rotation=45,
            cmap="Blues",
            values_format="d"
        )

        plt.title(f"{self.config.phase} Confusion Matrix")
        plt.tight_layout()
        plt.savefig(confusion_path, dpi=300)
        plt.close(fig)

        print("\nEvaluation results saved successfully!")

    # ==========================================
    # MLFLOW TRACKING
    # ==========================================

    def log_into_mlflow(self):

        mlflow.set_tracking_uri(self.config.mlflow_uri)

        mlflow.set_experiment(
            "Chest-Cancer-Classification"
        )

        with mlflow.start_run(
            run_name=f"VGG16-{self.config.phase}-Evaluation"
        ):

            # Log parameters
            mlflow.log_params({
                "model": "VGG16",
                "phase": self.config.phase,
                "image_size": str(self.config.params_image_size),
                "batch_size": self.config.params_batch_size,
                "learning_rate": self.config.learning_rate
            })

            # Log metrics
            mlflow.log_metrics(self.scores)

            # Log evaluation artifacts
            mlflow.log_artifacts(
                str(self.config.output_dir)
            )

            # Log the evaluated model file
            mlflow.log_artifact(
                str(self.config.path_of_model),
                artifact_path="model"
            )

            print("\nResults logged successfully to MLflow!")

    # ==========================================
    # COMPLETE EVALUATION PIPELINE
    # ==========================================

    def initiate_evaluation(self):

        self.get_validation_generator()

        self.load_model()

        self.evaluate_model()

        self.save_results()

        self.log_into_mlflow()

        print("\nModel evaluation completed successfully!")
