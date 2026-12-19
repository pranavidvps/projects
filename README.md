# SignBridge

SignBridge is a webcam-based Indian Sign Language (ISL) fingerspelling practice and recognition project. It recognizes the alphabet letters A-Z from hand landmarks, provides a single-sign learning mode with feedback, and includes a separate continuous fingerspelling mode that builds a letter transcript.

The project also contains classifier benchmarks and an experimental conditional GAN (cGAN) for generating landmark samples. The cGAN is an experiment, not part of the live recognition pipeline.

## What the project does

The main recognition pipeline is:

1. Capture webcam frames with OpenCV.
2. Detect up to two hands and their 21 landmarks per hand with MediaPipe.
3. Convert landmarks into the feature layout used by the training data.
4. Classify each frame as one of 26 letters with a trained scikit-learn model.
5. Smooth predictions over time and show recognition results or append letters to a transcript.

Each model input has 127 features: a two-hand indicator and x/y/z coordinates for 21 landmarks on each of two hand slots. A missing hand is represented by `-1`. The feature names and target-to-letter mapping are stored in `trained_models/feature_schema.json`.

This project focuses on alphabet/fingerspelling recognition. It does not translate general ISL sentences, identify arbitrary signs, or provide a language-level word or grammar translation system.

## Recognition modes

### Single-sign practice — `app.py`

The practice app asks the learner to practice one selected letter (A by default). It displays a reference image when one is available, overlays detected hand landmarks, shows the predicted letter and confidence, and provides feedback.

- Rule-based feedback is implemented in `core/coach.py`. Letter A has specific coaching logic; other letters use general feedback based on the selected and detected letters.
- Press **G** to request optional Gemini coaching. Press **C** to return to the live rule-based coach and **Q** to quit.
- Gemini coaching uses the local ISL profile retriever and live hand-angle/distance measurements to construct more specific guidance. Set `GEMINI_API_KEY` in a local `.env` file to enable it. Without a key, the app uses rule-based feedback.
- Reference images are loaded from `references/`. The current project snapshot contains images for A-D; other letters can still be selected, but no reference image will be shown unless one is added.

Run from the repository root:

```powershell
python app.py
python app.py B
```

### Continuous fingerspelling — `cslr_live.py`

This is a separate webcam mode that accumulates recognized letters into a transcript. It averages predictions from alternate hand-slot assignments, smooths frame predictions, requires a stable sign to be held before committing a letter, and can insert a space after a pause.

- A sign must remain stable for about 0.65 seconds before it is committed.
- Repeating the same letter requires a cooldown of about 1.4 seconds.
- A pause of about 1.8 seconds with no hands can insert a space.
- Use **Space** to insert a space manually, **Backspace** to delete, **C** to clear the transcript, and **Q** to quit.

The transcript is a sequence of recognized alphabet letters. Automatic spacing is only a pause heuristic; this mode does not infer words or translate sentences.

```powershell
python cslr_live.py
```

## Repository layout

| Path | Purpose |
|---|---|
| `app.py` | Single-letter webcam practice, live coach, and optional Gemini coach |
| `cslr_live.py` | Continuous webcam fingerspelling and transcript interface |
| `core/live_features.py` | Builds model-compatible features from MediaPipe hand landmarks |
| `core/coach.py` | Rule-based practice feedback |
| `core/generative_coach.py` | Optional Gemini coaching and biomechanical comparison |
| `core/hand_features.py` | Finger joint angles and fingertip distances |
| `core/isl_retriever.py` | Loads and retrieves local ISL letter profiles |
| `data/isl_landmarks.csv` | Landmark dataset expected by training and evaluation scripts |
| `models/hand_landmarker.task` | MediaPipe hand-landmark task model used by the webcam apps |
| `trained_models/` | Trained classifier, feature schema, training metrics, and evaluation CSVs |
| `references/` | Letter reference images used by the practice app |
| `build_knowledge_base.py` | Builds per-letter profiles from the landmark dataset |
| `evaluate_classifiers.py` | Compares classifiers on an isolated-sign test split |
| `evaluate_cslr.py` | Compares isolated recognition and a synthetic continuous-stream benchmark |
| `cgan/` | Experimental conditional GAN, data preparation, training, and analysis scripts |

## Setup

Use Python with the dependencies in `Requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r Requirements.txt
```

Run commands from the repository root because `app.py`, the training scripts, and evaluation scripts use paths relative to that directory. The CSV dataset is ignored by Git (`data/isl_landmarks.csv`); provide the dataset at that path before training, evaluating, or building the knowledge base. The webcam apps also need a working camera and the MediaPipe task model at `models/hand_landmarker.task`.

For optional Gemini coaching, create a local `.env` file containing:

```text
GEMINI_API_KEY=your_api_key
```

Do not commit API keys. `GEMINI_MODEL` may optionally be set to choose a Gemini model; the code defaults to `gemini-2.5-flash`.

## Training and evaluation

### Train the webcam classifier

```powershell
python train_model.py
```

The script makes a stratified 70% train / 15% validation / 15% test split with random state 42 and trains Random Forest, RBF SVM, and MLP classifiers. It selects the model with the highest validation accuracy, evaluates it on the test split, and writes:

- `trained_models/signbridge_classifier.joblib`
- `trained_models/feature_schema.json`
- `trained_models/training_results.json`
- `trained_models/confusion_matrix.csv`

The webcam apps load `trained_models/signbridge_classifier.joblib`. Re-run training if replacing that model, and keep the feature schema aligned with the trained model.

### Compare isolated classifiers

```powershell
python evaluate_classifiers.py
```

This benchmark compares Random Forest, RBF SVM, MLP, and a PyTorch 1D-CNN on a stratified 70/15/15 split. Its result is saved to `trained_models/model_level_comparison.csv`.

### Compare isolated and continuous recognition

```powershell
python evaluate_cslr.py
```

This script trains/evaluates the same four model families and writes `trained_models/cslr_and_isolated_comparison.csv`. Its continuous data is generated from held-out landmark samples rather than recorded videos; details and interpretation are in [Evaluation results](#evaluation-results).

### Generate the local ISL profile file

```powershell
python build_knowledge_base.py
```

This derives per-letter hand-use, finger-state, angle, and distance profiles from `data/isl_landmarks.csv` and writes `knowledge_base/isl_alphabet.json`. These profiles are dataset-derived heuristics, not an independently validated or authoritative ISL reference.

### Run the cGAN experiment

The cGAN scripts prepare a stratified training/validation split, normalize landmark coordinates, and train a class- and hand-count-conditioned generator and discriminator:

```powershell
python cgan\prepare_data.py
python cgan\preprocessing.py
python cgan\train.py
```

Training currently uses CPU and runs for 50 epochs. Checkpoints, generated samples, and analysis outputs are written under `cgan/outputs/`. The generated samples are experimental and are not used by either webcam app or by the production classifier training script.

## Evaluation results

The CSVs in `trained_models/` are recorded experiment outputs, not guarantees of accuracy on new users or in different camera conditions. Values below are percentages unless noted.

### Isolated-sign classifier comparison

From `trained_models/model_level_comparison.csv`:

| Model | Validation accuracy | Test accuracy | Macro F1 | Training time (seconds) |
|---|---:|---:|---:|---:|
| 1D-CNN | 99.8558% | **99.9607%** | 99.9609% | 1343.87 |
| MLP (Neural Net) | **99.8689%** | 99.8951% | 99.8961% | 51.60 |
| SVM (RBF) | **99.8689%** | 99.8820% | 99.8803% | **14.49** |
| Random Forest | 99.8427% | 99.8296% | 99.8315% | 85.17 |

In this run, the 1D-CNN had the highest test accuracy, while SVM was much faster to train. `train_model.py` does not train the 1D-CNN; it selects among Random Forest, SVM, and MLP. The benchmark results therefore should not be read as proof that the app's saved model is the CNN.

### Isolated and synthetic continuous comparison

From `trained_models/cslr_and_isolated_comparison.csv`:

| Model | Isolated test accuracy | Isolated macro F1 | Continuous frame accuracy | Exact word accuracy | CER | WER | Training time (seconds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1D-CNN | **99.9082%** | **99.9078%** | **96.8625%** | **100%** | 0% | 0% | 503.86 |
| MLP (Neural Net) | 99.8951% | 99.8961% | 95.2647% | **100%** | 0% | 0% | 17.97 |
| SVM (RBF) | 99.8820% | 99.8803% | 95.6655% | **100%** | 0% | 0% | **5.89** |
| Random Forest | 99.8296% | 99.8315% | 93.9833% | **100%** | 0% | 0% | 35.17 |

The isolated results for the 1D-CNN differ between the two CSVs because they are separate benchmark runs/configurations; in particular, `evaluate_cslr.py` uses a 12-epoch CNN configuration, while `evaluate_classifiers.py` uses its own training configuration. Training times also depend on the machine and run.

### How to interpret the continuous benchmark

`evaluate_cslr.py` creates 400 synthetic letter sequences of length 4-7. It holds sampled test-set landmark examples for seven frames per letter and inserts two linearly interpolated frames between adjacent letters. It then applies frame-level prediction, majority smoothing, and short-run filtering before calculating frame accuracy, exact sequence accuracy, character error rate (CER), and word error rate (WER).

The reported 100% exact sequence accuracy and 0% CER/WER therefore describe this generated benchmark only. They are not real-video or real-conversation CSLR results: the script does not evaluate natural signing speed, real transitions, signer variation, occlusion, or genuine word boundaries. Further validation on recorded, signer-separated continuous footage is needed before making real-world CSLR accuracy claims.

### cGAN experiment

The cGAN conditions generated landmark coordinates on the target letter and whether the sign uses one or two hands. Its current analysis indicates a quality/diversity limitation: the saved `cgan/outputs/final_analysis/final_model_comparison.csv` reports generated landmark diversity far below real-sample diversity (about 0.012-0.019 versus 0.183), despite generated-sample recognition around 83-86% in that analysis. The saved generated confusion matrix also shows letter-specific confusions. These results are exploratory and do not establish that synthetic samples improve recognition.

## Limitations and next validation steps

- The headline isolated metrics are measured on a random held-out split of the available landmark dataset. The saved results do not demonstrate signer-independent or recording-session-independent generalization.
- The synthetic continuous benchmark is not a substitute for testing on naturally recorded continuous fingerspelling videos.
- The continuous webcam mode commits individual alphabet letters using a dwell-time state machine; its spaces are pause-based and it does not recognize words or ISL grammar.
- Webcam behavior can vary with camera framing, lighting, hand orientation, occlusion, and MediaPipe tracking quality.
- The app's reference images currently cover A-D only, and the optional Gemini coach requires an API key and network access.
- The local knowledge base is computed from the dataset using simple angle/distance thresholds; it should be checked against reliable ISL sources and native signers before being treated as authoritative instruction.
- cGAN output is experimental and is not included in the live or production training flow.

## License and data

No project license or dataset license is specified in this repository snapshot. Confirm the applicable licenses and permissions before redistribution or use of the dataset, images, or trained artifacts.
