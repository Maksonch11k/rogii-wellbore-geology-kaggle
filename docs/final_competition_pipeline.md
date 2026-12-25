# Final Master Pipeline: ROGII Wellbore Geology Prediction

## 1. Introduction
This document serves as the definitive master plan for the ROGII Wellbore Geology Prediction competition. Synthesizing the Deep Learning strategies of Agent B, the Physics-Informed Feature Engineering of Agent C, and the final pragmatic constraints ruled by the Arbiter (Agent E), this pipeline balances high predictive accuracy with strict computational feasibility. The ultimate goal is to process complex geological and trajectory data within Kaggle's 9-hour, single/dual NVIDIA T4 GPU inference constraint.

## 2. Feature Engineering

The feature engineering strategy combines the best physical and geological representations from the team to ensure the models capture both local physical transitions and global spatial context.

### A. Sequential Log Features
*   **Raw & Normalized GR:** Standard min-max or z-score normalization applied per well to stabilize inputs.
*   **Derivative GR (dGR/dMD):** First and second derivatives of the Gamma Ray log to make the network invariant to baseline shifts and to highlight geological boundaries and layer transitions.

### B. Geophysical & Geosteering Trajectory Features
*   **Delta Coordinates:** $\Delta X, \Delta Y, \Delta Z$ calculated between consecutive measurement points to capture the dynamic path of the wellbore.
*   **Signed Azimuth Encoding:** Sine and cosine transformations of the azimuth to represent continuous up-dip or down-dip drilling.
*   **Q-3D Tortuosity:** Quantifies micro-adjustments in the trajectory, capturing the "intent" of the driller (e.g., active geosteering to stay within a pay zone).

### C. Spatial, Structural & Alignment Features
*   **Distance to Nearest Typewells:** Euclidean and along-strata distances providing proximity context to reference wells.
*   **Apparent Local Dip & Relative TVT (True Vertical Thickness):** Decouples absolute depth (Z) from stratigraphic thickness using the local dip angle.
*   **Derivative Dynamic Time Warping (DDTW):** Aligns the shapes (derivatives) of horizontal GR logs against vertical reference logs to mitigate absolute calibration errors.
*   **Wasserstein Distance / Optimal Transport:** Robust metrics used as features to align GR signals, elegantly handling missing layers (unconformities) and phase shifts.

## 3. Strict Deep Learning Architectures

In strict adherence to the Arbiter's ruling, computationally exorbitant methods (e.g., fPINNs, SPDEs, TDA, and heavy $O(N^2)$ Transformers) are excluded. The pipeline relies strictly on the following highly efficient deep learning architectures:

### A. 1D U-Net (Segmentation Approach)
Treats the wellbore trajectory as a 1D image, mapping an input sequence of $[N \times \text{Features}]$ to an output sequence of $[N \times 1]$ for TVT. The contracting path captures the global geological trend, while the expansive path with skip connections localizes exact boundary transitions.

### B. State Space Models (Mamba)
Replaces standard Attention-based Transformers. State Space Models like Mamba handle long 1D sequences with highly efficient linear-time $O(N)$ complexity. This continuous state space approach mirrors a learnable Particle Filter, efficiently tracking the hidden state of the estimated geological layer as new GR measurements stream in.

## 4. Validation Strategy

To respect the spatial nature of the data (Tobler's First Law of Geography) and prevent catastrophic leaderboard shake-up, validation is strictly structured:

*   **Spatial Group K-Fold:** The field is divided into discrete geographic blocks (e.g., 2km x 2km grids). All wells within a specific block are assigned to the same fold, ensuring the model generalizes across geological regions rather than memorizing local neighborhood data.
*   **Adversarial Validation:** A simple classifier is trained to predict the validation fold (or distinguish between train and test sets) based purely on spatial inputs. If the model can easily differentiate the spatial splits, the features (like absolute X/Y coordinates) are leaking data and must be regularized.

## 5. Inference Strategy & Kaggle Constraints

The following optimizations are mandatory to ensure the pipeline executes within the Kaggle 9-hour T4 GPU limit:

*   **Dynamic Batching:** Grouping well sequences of similar lengths to minimize padding overhead during inference.
*   **Mixed Precision (FP16):** Essential for maintaining memory footprint within the 16GB VRAM constraint while accelerating execution.
*   **ONNX/TensorRT Compilation:** Final PyTorch models will be exported to ONNX and compiled with TensorRT to strip Python overhead and maximize throughput for the final submission.
