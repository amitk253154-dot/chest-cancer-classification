
import tensorflow as tf
import math

from pathlib import Path
from cnnClassifier.entity.config_entity import TrainingConfig


class Training:

    def __init__(self, config: TrainingConfig):
        self.config = config

    # ==========================================
    # PHASE 1: LOAD BASE MODEL
    # ==========================================

    def get_base_model(self):

        self.model = tf.keras.models.load_model(
            self.config.updated_base_model_path
        )

    # ==========================================
    # DATA GENERATORS
    # ==========================================

    def train_valid_generator(self):

        # VGG16 preprocessing
        datagenerator_kwargs = dict(
            preprocessing_function=tf.keras.applications.vgg16.preprocess_input
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear"
        )

        # Validation generator
        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.validation_data,
            shuffle=False,
            class_mode="categorical",
            **dataflow_kwargs
        )

        # Training generator
        if self.config.params_is_augmentation:

            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                rotation_range=15,
                horizontal_flip=True,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1,
                **datagenerator_kwargs
            )

        else:

            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                **datagenerator_kwargs
            )

        self.train_generator = train_datagenerator.flow_from_directory(
            directory=self.config.training_data,
            shuffle=True,
            class_mode="categorical",
            **dataflow_kwargs
        )

        # Test generator
        test_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.test_generator = test_datagenerator.flow_from_directory(
            directory=self.config.test_data,
            shuffle=False,
            class_mode="categorical",
            **dataflow_kwargs
        )

        # Check class mappings
        print("\nTraining classes:", self.train_generator.class_indices)
        print("Validation classes:", self.valid_generator.class_indices)
        print("Test classes:", self.test_generator.class_indices)

    # ==========================================
    # SAVE MODEL
    # ==========================================

    @staticmethod
    def save_model(path: Path, model: tf.keras.Model):

        model.save(path)

    # ==========================================
    # PHASE 1: TRAIN MODEL
    # ==========================================

    def train(self):

        self.steps_per_epoch = math.ceil(
            self.train_generator.samples /
            self.train_generator.batch_size
        )

        self.validation_steps = math.ceil(
            self.valid_generator.samples /
            self.valid_generator.batch_size
        )

        callbacks = [

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True
            ),

            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.2,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]

        # Train model
        history = self.model.fit(
            self.train_generator,
            epochs=self.config.params_epochs,
            steps_per_epoch=self.steps_per_epoch,
            validation_steps=self.validation_steps,
            validation_data=self.valid_generator,
            callbacks=callbacks
        )

        # Save Phase 1 model
        self.save_model(
            path=self.config.trained_model_path,
            model=self.model
        )

        print("\nPhase 1 training completed!")

        return history

    # ==========================================
    # PHASE 2: FINE-TUNING
    # ==========================================

    def fine_tune(self):

        # 1. Load Phase 1 trained model
        self.model = tf.keras.models.load_model(
            self.config.trained_model_path,
            compile=False
        )

        # 2. Identify VGG16 base model
        nested_vgg = None

        for layer in self.model.layers:
            if isinstance(layer, tf.keras.Model) and "vgg16" in layer.name.lower():
                nested_vgg = layer
                break

        # 3. Freeze all layers initially
        self.model.trainable = True

        if nested_vgg is not None:

            # Nested VGG16 architecture
            nested_vgg.trainable = True

            for layer in nested_vgg.layers:
                layer.trainable = layer.name.startswith("block5_")

            for layer in self.model.layers:
                if layer is not nested_vgg:
                    layer.trainable = isinstance(
                        layer,
                        (
                            tf.keras.layers.GlobalAveragePooling2D,
                            tf.keras.layers.Dense,
                            tf.keras.layers.Dropout
                        )
                    )

        else:

            # Directly accessible VGG16 layers
            for layer in self.model.layers:

                layer.trainable = False

                if layer.name.startswith("block5_"):
                    layer.trainable = True

                # Classification head remains trainable
                if isinstance(layer, (
                    tf.keras.layers.GlobalAveragePooling2D,
                    tf.keras.layers.Dense,
                    tf.keras.layers.Dropout
                )):
                    layer.trainable = True

        # 4. Display trainable layers
        print("\nTrainable layers:")

        for layer in self.model.layers:

            if layer.trainable:
                print(layer.name)

            if isinstance(layer, tf.keras.Model):
                for inner_layer in layer.layers:
                    if inner_layer.trainable:
                        print("  ", inner_layer.name)

        # 5. Compile with a smaller learning rate
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=0.00001
            ),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        # 6. Calculate training steps
        self.steps_per_epoch = math.ceil(
            self.train_generator.samples /
            self.train_generator.batch_size
        )

        self.validation_steps = math.ceil(
            self.valid_generator.samples /
            self.valid_generator.batch_size
        )

        # 7. Callbacks
        callbacks = [

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True
            ),

            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.2,
                patience=2,
                min_lr=1e-7,
                verbose=1
            )
        ]

        # 8. Fine-tune model
        history = self.model.fit(
            self.train_generator,
            epochs=10,
            steps_per_epoch=self.steps_per_epoch,
            validation_data=self.valid_generator,
            validation_steps=self.validation_steps,
            callbacks=callbacks
        )

        # 9. Save Phase 2 model separately
        self.save_model(
            path=self.config.phase2_model_path,
            model=self.model
        )

        print("\nPhase 2 fine-tuning completed!")

        return history



