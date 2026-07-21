# Part 1 - Import all libraries we need
import numpy as np
import os
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.utils import to_categorical

from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Part 2 - Settings (you can change these)
INIT_LR = 1e-4        # learning rate - how fast model learns
EPOCHS = 20           # how many times model sees all images
BS = 32               # batch size - how many images processed at once

DIRECTORY = r"..\dataset"   # path to your dataset folder
CATEGORIES = ["with_mask", "without_mask"]  # your two folders

# Part 3 - Load all images from dataset folder
print("[INFO] Loading images from dataset...")

data = []    # will store all images
labels = []  # will store matching labels (with_mask or without_mask)

for category in CATEGORIES:
    path = os.path.join(DIRECTORY, category)
    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        
        try:
            # Load image and resize to 224x224 (MobileNetV2 requirement)
            image = load_img(img_path, target_size=(224, 224))
            image = img_to_array(image)
            image = preprocess_input(image)
            
            data.append(image)
            labels.append(category)
        except Exception as e:
            # Skip any broken/corrupt images
            print(f"[WARNING] Skipping {img_name}: {e}")

print(f"[INFO] Loaded {len(data)} images total")

# Part 4 - Prepare data for training
print("[INFO] Preparing data...")

# Convert to numpy arrays (numbers instead of images)
data = np.array(data, dtype="float32")
labels = np.array(labels)

# Convert text labels to numbers
# with_mask = [1,0]   without_mask = [0,1]
lb = LabelBinarizer()
labels = lb.fit_transform(labels)
labels = to_categorical(labels)

# Split: 80% for training, 20% for testing
(trainX, testX, trainY, testY) = train_test_split(
    data, labels,
    test_size=0.20,
    stratify=labels,
    random_state=42
)

# Data augmentation - creates variations of images
# (flips, rotations) so model learns better
aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

print("[INFO] Data prepared successfully")

# Part 5 - Build MobileNetV2 model
print("[INFO] Building model...")

# Load MobileNetV2 - a pre-trained model that already knows
# how to recognize shapes, edges, and patterns from ImageNet
baseModel = MobileNetV2(
    weights="imagenet",
    include_top=False,          # remove original classification layer
    input_tensor=Input(shape=(224, 224, 3))
)

# Build our custom head on top of MobileNetV2
# This is the part that will learn mask vs no mask
headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel)  # 2 = mask or no mask

# Combine base + head into final model
model = Model(inputs=baseModel.input, outputs=headModel)

# Freeze base layers - we don't want to retrain MobileNetV2
# We only want to train our custom head
for layer in baseModel.layers:
    layer.trainable = False

print("[INFO] Model built successfully")

# Part 6 - Train the model
print("[INFO] Compiling model...")

opt = Adam(learning_rate=INIT_LR, decay=INIT_LR / EPOCHS)
model.compile(
    loss="binary_crossentropy",
    optimizer=opt,
    metrics=["accuracy"]
)

print("[INFO] Training started... (this will take 5-15 minutes)")
print("[INFO] You will see 20 epochs of progress below")

H = model.fit(
    aug.flow(trainX, trainY, batch_size=BS),
    steps_per_epoch=len(trainX) // BS,
    validation_data=(testX, testY),
    validation_steps=len(testX) // BS,
    epochs=EPOCHS
)

# Evaluate on test data
print("[INFO] Evaluating model...")
predIdxs = model.predict(testX, batch_size=BS)
predIdxs = np.argmax(predIdxs, axis=1)
print(classification_report(
    testY.argmax(axis=1),
    predIdxs,
    target_names=lb.classes_
))

# Save the trained model
print("[INFO] Saving model...")
model.save("..\model\mask_detector.h5")
print("[INFO] Model saved to model/mask_detector.h5")

# Save training accuracy graph
plt.style.use("ggplot")
plt.figure()
plt.plot(H.history["loss"], label="train_loss")
plt.plot(H.history["val_loss"], label="val_loss")
plt.plot(H.history["accuracy"], label="train_acc")
plt.plot(H.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig(os.path.join(BASE_DIR, "model", "training_plot.png"))
print("[INFO] Training plot saved to model/training_plot.png")

