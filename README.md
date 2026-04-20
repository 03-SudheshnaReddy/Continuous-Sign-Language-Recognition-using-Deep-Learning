# Continuous Sign Language Recognition using Deep Learning

## 1. Introduction

### Dataset Collection Overview

The dataset used in this project was collected as part of a group-wise Continuous Sign Language dataset creation process. Each student recorded 5 assigned sentences, and each sentence was recorded 5 times to capture repeated signing samples. In total, recordings were collected from around 110 students, which helped create a larger dataset with variations in signer style, speed, hand movement, and body posture. These recorded videos were then processed and converted into frame-wise feature sequences for model training.

### 1.1 Problem Description

Continuous Sign Language Recognition (CSL) focuses on translating a sequence of gestures from a video into meaningful sentences. Unlike isolated sign recognition, where only a single gesture is identified, CSL requires understanding both spatial information (hand shapes, body posture) and temporal information (movement of gestures across frames). This makes the problem more complex, as the model must interpret an entire sequence rather than individual images.

### 1.2 Objective

The objective of this model is to develop a deep learning-based system that takes video input of sign language gestures and predicts the corresponding sentence. The model aims to learn both spatial and temporal dependencies in order to accurately classify continuous gesture sequences into predefined sentence labels.

## 2. Data Preparation for Modeling

### 2.1 Video Processing

The dataset consists of videos representing different sign language sentences. The videos were loaded in the form of pre-extracted CSV feature files rather than raw video frames. Each CSV file represented one Continuous Sign Language video, where every row corresponded to a frame and the columns contained numerical motion or landmark features of the signer. The dataset directory was searched recursively to collect all CSV files, and each file was read using pandas. The sentence label for each sample was obtained from the parent folder name, which represented the phrase or sentence being signed.

After loading each CSV file, the frame column was removed if present, since it only stored the frame index and did not provide useful signing information. The remaining feature columns were converted into a NumPy array to form a frame-wise sequence for the model. Invalid, empty, or corrupted files were skipped to maintain data quality. Thus, each video was transformed into a structured numerical sequence along with its corresponding sentence label for training and testing.

### 2.2 Frame Extraction Strategy

We used MediaPipe Holistic model to extract body and hand landmarks from each frame. Each frame contains:

- 33 pose landmarks
- 21 left hand landmarks
- 21 right hand landmarks

Each landmark consists of `(x, y, z)` coordinates. Therefore, every frame produced 75 landmarks in total, resulting in `75 x 3 = 225` numerical features per frame.

<p align="center">
  <img src="MediaPipeHandPose.jpeg" alt="MediaPipe hand pose landmark structure" width="90%">
  <br>
  <em>Figure 1: MediaPipe hand pose landmark structure showing 21 landmarks detected.</em>
</p>

The extracted features are stored as CSV files for efficient training. Each video was converted into a sequence of frames to capture temporal information. Frames were extracted using a fixed sampling strategy to ensure uniform input size across all videos. Instead of using all frames, a fixed number of frames were selected at regular intervals from each video. This helped in reducing redundancy while preserving important motion information. In cases where videos had fewer frames, padding or repetition techniques were used to maintain consistency in sequence length. This step ensured that all input sequences had the same dimensions required by sequence models.

### 2.3 Preprocessing Steps

The extracted frames underwent several preprocessing steps to make them suitable for model training:

- **CSV File Checking:** Each extracted feature CSV file was checked before training. Empty, corrupted, or unreadable files were skipped to avoid errors during model training.
- **Frame Resizing:** All frames were resized to a fixed dimension to ensure uniformity in input size. Each frame contained 225 features obtained from pose and hand landmarks.
- **Normalization:** Since videos had different durations, all sequences were converted to a fixed length of 80 frames using linear interpolation. This ensured that every input sample had the same shape.
- **Feature Structuring:** The sequence of frames was converted into structured numerical arrays representing temporal sequences.
- **Label Encoding:** Sentence labels were converted into numerical form using encoding techniques for multi-class classification.
- **Sequence Formation:** Frames were grouped into sequences representing each video sample.
- **Padding/Truncation:** Sequences were padded or truncated to maintain a fixed length across all samples.
- **Dataset Splitting:** The processed dataset was divided into training and testing sets to evaluate model performance on unseen data.

These steps ensured that the raw video data was transformed into a clean, structured, and model-ready format suitable for both LSTM and Transformer architectures.

### 2.4 Dataset Splitting

The dataset was divided into training and testing sets for both LSTM and Transformer models using the same split configuration. A stratified split was applied so that the class distribution of sentence labels was maintained in both the training and testing sets.

**LSTM Model:**

- Training data shape: `(2162, 80, 225)`
- Testing data shape: `(541, 80, 225)`
- Training labels shape: `(2162,)`
- Testing labels shape: `(541,)`

**Transformer Model:**

- Training data shape: `(2162, 80, 225)`
- Testing data shape: `(541, 80, 225)`
- Training labels shape: `(2162,)`
- Testing labels shape: `(541,)`

This corresponds to approximately an 80:20 train-test split, where 2162 samples were used for training and 541 samples were used for testing. Each input sample had the shape `(80, 225)`, where 80 represents the fixed number of frames and 225 represents the landmark-based feature values per frame.

## 3. Model Architecture

### 3.1 Description of the Model Used

Two sequence models were used for Continuous Sign Language Recognition: LSTM and Transformer. Both models take sequential frame features as input and predict sentence-level classes.

The BiLSTM model contains a bidirectional LSTM layer followed by dropout and a fully connected classification layer. It reads the input sequence in both forward and backward directions and produces a sentence-level prediction. The Transformer Encoder model first projects the 225-dimensional frame features into a 128-dimensional embedding, adds positional encoding, passes the sequence through Transformer encoder layers, applies mean pooling, and finally uses a fully connected layer to classify the sequence into one of 136 sentence classes.

### 3.2 Architecture Diagram and Explanation of Each Component

**LSTM Model:**

- **Input Sequence (`80 x 225`):** Represents 80 time steps (frames), each with 225 features extracted from the video.
- **Bidirectional LSTM (128 units):** Processes the sequence in both forward and backward directions, allowing the model to capture past and future context in the gesture sequence.
- **Dropout (`p = 0.3`):** Randomly disables 30% of neurons during training to prevent overfitting and improve generalization.
- **Fully Connected Layer (`256 -> 136`):** Converts the LSTM output features into class scores for 136 sentence classes.
- **Output Layer:** Produces the final predicted sentence class using softmax probabilities.

**LSTM Architecture:**

```text
+---------------------------+
|      Input Sequence       |
|        (80 x 225)         |
+---------------------------+
             |
             v
+---------------------------+
|     Bidirectional LSTM    |
|        (128 units)        |
+---------------------------+
             |
             v
+---------------------------+
|          Dropout          |
|         (p = 0.3)         |
+---------------------------+
             |
             v
+---------------------------+
|   Fully Connected Layer   |
|        (256 -> 136)       |
+---------------------------+
             |
             v
+---------------------------+
|           Output          |
|      Sentence Class       |
+---------------------------+
```

**Transformer Model:**

- **Input Sequence (`80 x 225`):** Sequence of 80 frames, each represented by 225 features.
- **Linear Layer (`225 -> 128`):** Reduces input feature size to 128 dimensions for efficient processing.
- **Positional Encoding:** Adds information about the position of each frame in the sequence, since Transformers do not inherently understand order.
- **Transformer Encoder (2 Layers):** Uses multi-head attention and feed-forward networks to capture relationships between all frames in the sequence.
- **Feed-Forward Layers (`128 -> 512 -> 128`):** Learn complex patterns and refine feature representations.
- **Dropout (`0.4-0.5`):** Prevents overfitting by randomly dropping neurons.
- **Fully Connected Layer (`128 -> 136`):** Maps learned features to 136 output classes.
- **Output Layer:** Produces final sentence prediction using softmax.

**Transformer Architecture:**

```text
+---------------------------+
|      Input Sequence       |
|        (80 x 225)         |
+---------------------------+
             |
             v
+---------------------------+
|        Linear Layer       |
|        (225 -> 128)       |
+---------------------------+
             |
             v
+---------------------------+
|    Positional Encoding    |
+---------------------------+
             |
             v
+---------------------------+
|    Transformer Encoder    |
|        (2 Layers)         |
+---------------------------+
             |
             v
+---------------------------+
|          Dropout          |
|         (p = 0.5)         |
+---------------------------+
             |
             v
+---------------------------+
|   Fully Connected Layer   |
|        (128 -> 136)       |
+---------------------------+
             |
             v
+---------------------------+
|           Output          |
|      Sentence Class       |
+---------------------------+
```

### 3.3 Reason for Choosing the Architecture

These architectures were selected because the input data is sequential and the order of frames is important for understanding a signed sentence. A normal classifier would not be sufficient because it would not effectively capture how hand and body movements change over time.

The BiLSTM was used as a baseline because recurrent models are commonly used for temporal sequence learning. The Transformer Encoder was chosen as the final model because self-attention allows it to compare all frames in a sequence and learn important relationships between distant time steps. This is useful in Continuous Sign Language Recognition, where meaningful motion patterns may occur across different parts of the video.

## 4. Training Setup

### 4.1 Loss Function

Categorical Cross-Entropy loss function was used for multi-class classification because the model predicts one class from multiple possible sentence labels.

### 4.2 Batch Size

A batch size of 16 was used for training both models. This means that 16 video feature sequences were passed through the model at a time before updating the model weights.

### 4.3 Number of Epochs

The maximum number of training epochs was set to 50. Early stopping was also used with a patience value of 5, meaning training stopped if the validation loss did not improve for 5 consecutive epochs. In the final recorded training, the LSTM model trained for 40 epochs, while the Transformer model trained for 49 epochs.

### 4.4 Hardware/Software Used

The models were trained on a GPU-enabled system. The implementation was done using Python and PyTorch. Other supporting libraries used for data handling, preprocessing, evaluation, and visualization included NumPy, pandas, scikit-learn, and Matplotlib.

## 5. Evaluation and Results

### 5.1 Metrics Used

The performance of the both models was evaluated using accuracy, loss, precision, recall, BLEU Score and F1-score.

<p align="center">
  <img src="transformer _plot.png" alt="Training and validation accuracy and loss for Transformer model" width="90%">
  <br>
  <em>Figure 4: Training and Validation Accuracy and Loss for Transformer Model</em>
</p>

<p align="center">
  <img src="lstm_plot.png" alt="Training and validation accuracy and loss for LSTM model" width="90%">
  <br>
  <em>Figure 5: Training and Validation Accuracy and Loss for LSTM Model</em>
</p>

### 5.2 Quantitative Results

The dataset consisted of 2703 valid samples across 136 sentence classes. Both the LSTM and Transformer models were trained using a batch size of 16, with a maximum of 50 epochs. The LSTM model used a learning rate of 0.001, while the Transformer model used a learning rate of 0.0005.

The LSTM model achieved a test loss of 0.8736 and a test accuracy of 0.7893, showing moderate performance on the sentence classification task. In comparison, the Transformer model achieved a lower test loss of 0.5336 and a higher test accuracy of 0.8909. This indicates that the Transformer model was more effective in capturing temporal dependencies and sentence-level patterns in the sign language sequences.

| Model | Learning Rate | Test Loss | Test Accuracy | BLEU Score |
|---|---:|---:|---:|---:|
| LSTM | 0.001 | 0.8736 | 0.7893 | 0.7805 |
| Transformer | 0.0005 | 0.5336 | 0.8909 | 0.8593 |

<p align="center"><em>Table 1: Performance comparison of LSTM and Transformer models</em></p>

The classification report for the Transformer model showed an overall accuracy of 0.89. The macro average precision, recall, and F1-score were approximately 0.89, 0.89, and 0.88 respectively. The weighted average precision, recall, and F1-score were 0.91, 0.89, and 0.89 respectively.

| Metric Type | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Macro Average | 0.89 | 0.89 | 0.88 |
| Weighted Average | 0.91 | 0.89 | 0.89 |

<p align="center"><em>Table 2: Detailed classification metrics for the Transformer model</em></p>

Overall, the Transformer model outperformed the LSTM model in terms of test loss, accuracy, and BLEU score. Therefore, the Transformer was selected as the final model for sentence-level Continuous Sign Language recognition.

### 5.3 Sample Predictions

Sample predictions were analyzed to compare the sentence-level recognition performance of the LSTM and Transformer models. Both models correctly classified several sentences such as "what are you doing", "prepare the bed", "wear the shirt", and "shall we go outside". These correct predictions show that both models were able to learn common temporal patterns from the extracted landmark sequences.

However, the LSTM model produced more misclassifications compared to the Transformer model. For example, the LSTM predicted "can you repeat that please" instead of the actual sentence "do not abuse him", indicating difficulty in capturing complex temporal dependencies across the full signing sequence. The Transformer model showed improved performance and produced more consistent predictions, although minor errors were still observed, such as predicting "do not be stubborn" instead of "do not abuse him". Overall, the sample predictions show that the Transformer model was more accurate and reliable for sentence-level Continuous Sign Language recognition.

| Actual Sentence | LSTM Prediction | Transformer Prediction |
|---|---|---|
| what are you doing | what are you doing | what are you doing |
| prepare the bed | prepare the bed | prepare the bed |
| wear the shirt | wear the shirt | wear the shirt |
| shall we go outside | shall we go outside | shall we go outside |
| do not abuse him | can you repeat that please | do not be stubborn |

<p align="center"><em>Table 3: Sample predictions from LSTM and Transformer models</em></p>

### 5.4 Confusion Matrix

**LSTM Model:**

```text
[[6 0 0 ... 0 0 0]
 [0 7 0 ... 0 0 0]
 [0 0 7 ... 0 0 0]
 ...
 [1 0 0 ... 3 0 0]
 [0 0 0 ... 0 4 0]
 [0 0 0 ... 0 0 1]]
```

**Transformer Model:**

```text
[[7 0 0 ... 0 0 0]
 [0 7 0 ... 0 0 0]
 [0 0 7 ... 0 0 0]
 ...
 [0 0 0 ... 4 0 0]
 [0 0 0 ... 0 4 0]
 [0 0 0 ... 0 0 1]]
```

For the Transformer model, most predictions were concentrated along the diagonal, which indicates that the model correctly classified many sentence samples. However, some misclassifications were also observed between sentences. This helped identify which sentence classes were difficult for the model to distinguish. Overall, the confusion matrix showed that the Transformer model produced fewer errors compared to the LSTM model.

## 6. Discussion and Limitations

### 6.1 Observations from Results

- The Transformer model outperformed the LSTM model, achieving higher accuracy (`0.8909` vs `0.7893`) and lower loss (`0.5336` vs `0.8736`).
- The BLEU score also improved from `0.7805` (LSTM) to `0.8593` (Transformer), indicating better sentence-level prediction quality.
- The Transformer model demonstrated better generalization and more consistent predictions compared to LSTM.
- The LSTM model showed moderate performance and struggled with capturing complex temporal dependencies.

### 6.2 Errors and Failure Cases

- Both models showed misclassification in sentences with similar gesture patterns.
- The LSTM model produced more incorrect predictions, especially for complex or similar sequences.
- The Transformer model reduced errors but still showed confusion in cases with subtle motion differences.
- Errors were mainly observed in overlapping or visually similar gesture classes.

### 6.3 Limitations of the Model

- The model performs sentence-level classification, limiting generalization to unseen sentences.
- Performance depends on dataset size and class balance across 136 classes.
- Variations in signing speed, hand movement style, body posture, and signer differences may not be fully captured.
- LSTM struggles with long-range dependencies.
- The Transformer model requires higher computational resources compared to the LSTM model.

### 6.4 Possible Improvements

- Increase the dataset size and balance the class distribution across all sentence classes.
- Apply data augmentation to handle variations in signing speed, hand position, body posture, and signer style.
- Include richer landmark features such as facial landmarks, hand orientation, and motion-based features.
- Use sequence-to-sequence models for flexible sentence generation instead of fixed sentence classification.
- Combine CNN or Vision Transformer-based visual feature extraction with a Transformer sequence model for improved performance on raw video input.

## 7. Conclusion

This project developed a Continuous Sign Language Recognition (CSL) system to translate video-based gesture sequences into sentence-level outputs using a dataset of 2703 samples across 136 classes. After preprocessing through frame extraction and label encoding, both LSTM and Transformer models were implemented to capture temporal dependencies. The models were trained with a batch size of 16 for up to 50 epochs, using learning rates of 0.001 (LSTM) and 0.0005 (Transformer). The LSTM model achieved a test accuracy of 0.7893 with a loss of 0.8736, while the Transformer model achieved a higher accuracy of 0.8909 and lower loss of 0.5336. Additionally, the BLEU score improved from 0.7805 (LSTM) to 0.8593 (Transformer), indicating better sentence-level prediction quality. Overall, the results show that the Transformer model provides better generalization and performance compared to the LSTM model.
