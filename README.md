# Wildlife Re-Identification: Hyenas and Leopards

Open-set animal re-identification for a course Kaggle competition (Machine Learning, IIIT Delhi, Monsoon 2026, Project 3).
Given a photo of a spotted hyena or a leopard, the system ranks the five most likely known individuals from a catalogue, or decides that the animal is **new** and has never been seen before.

The final model reaches **0.858 MAP@5** on the public leaderboard (rank 15), up from a **0.773** baseline. It uses only classical machine learning on the provided features: no deep-learning training, no pretrained models and no external data.

---

## Highlights

- **Open-set recognition with calibrated novelty.** Instead of one fixed threshold, a learned verifier scores each candidate identity, and a calibrated probability decides when an animal is new. On test, the predicted share of new animals (0.303) closely matches the true share (0.311).
- **Local feature matching at scale.** A HotSpotter-style LNBNN voting scheme matches every SIFT keypoint of a query against millions of catalogue keypoints. It uses an inverted-file nearest-neighbour index written from scratch in NumPy, so it runs offline.
- **Geometric verification.** RootSIFT matching with the ratio test, followed by RANSAC, confirms that spot patterns line up spatially.
- **Test-like training splits.** Validation and training splits hold out whole sighting events (burst photos), and later the hardest view of an animal. This removes near-duplicate leakage and teaches the verifier what difficult real matches look like.
- **Transductive pooling.** A pair model links test photos that show the same animal, so burst shots get consistent answers. No test labels are used.

## Results

| Version | Main idea | Public LB (MAP@5) |
|---|---|---|
| V1 | Cosine kNN on MiewID embeddings with a novelty threshold (baseline) | 0.77255 |
| V2 | PCA whitening and LDA metric learning, learned verifier, Platt-calibrated novelty | 0.79257 |
| V3 | V2 + SIFT and RANSAC evidence, LightGBM verifier, test-graph pooling | 0.82384 |
| V5 | V3 + LNBNN keypoint voting over the whole catalogue, candidate rescue | 0.85330 |
| **V6 (final)** | V5 + viewpoint-filtered votes, agreement-aware pooling, verifier trained on hard splits | **0.85794** |

Total gain over the baseline: **+0.085 MAP@5** (+11% relative).

## How it works

```
query image
   |
   |-- MiewID descriptor --> PCA whitening + LDA --> top-10 candidate identities
   |
   |-- SIFT keypoints ----> LNBNN voting over all catalogue keypoints --> rescue missed identities
   |                    \-> ratio-test matching + RANSAC on candidate images
   |
   v
LightGBM verifier (embedding, geometry and keypoint-vote features per candidate)
   |
   v
calibrated P(identity) and P(new)  -->  pooling across matching test photos  -->  top-5 labels
```

1. **Embedding stage.** MiewID descriptors are L2-normalised, PCA-whitened to 768 dimensions and projected with LDA trained on catalogue identities. Each identity is scored by its best and top-3 mean similarity.
2. **Local evidence.** Each query keypoint votes for identities in proportion to how much closer they are than the nearest other identity, so distinctive spots count and common texture does not. RANSAC inlier counts against the top images of each candidate add geometric evidence.
3. **Verification and calibration.** A LightGBM classifier is trained on inner open-set splits of the training data. Candidate probabilities and the new-animal option share one distribution, and a Platt step calibrates P(new).
4. **Pooling.** A pair model estimates whether two test photos show the same animal; confident pairs average their predictions.

## Repository structure

| File | Description |
|---|---|
| `final_gr19.ipynb` | Final report notebook: runs V1, V3 and V6 end to end and writes their submission files, with analysis of each step |
| `p3_g19_v1.ipynb` | V1 baseline and data exploration |
| `p3_g19_v2.ipynb`, `reid_v2.py` | V2: metric learning, calibrated verifier, encounter-aware splits |
| `p3_g19_v3.ipynb`, `reid_v3_full.py` | V3: SIFT geometry, LightGBM, pooling |
| `p3_g19_v5.ipynb` | V5: LNBNN keypoint voting |
| `p3_g19_v6.ipynb` | V6: final model |
| `submission_v2.csv` | Example submission file |

Each Kaggle submission is marked with a git tag.

## Running

The notebooks are written for a Kaggle CPU notebook (no GPU and no internet needed).

1. Attach the competition data: `train.csv`, `test.csv`, `miewid_features.npy`, `miewid_ids.csv` and the SIFT feature folders.
2. Open `final_gr19.ipynb` and run all cells. It writes `submission_v1.csv`, `submission_v3.csv` and `submission_v6.csv`.

Dependencies: Python 3, NumPy, pandas, scikit-learn, LightGBM, OpenCV.

The competition data is provided through the course and is not included in this repository.

## Constraints

The competition allowed only the provided features (MiewID descriptors and SIFT keypoints), classical models and standard libraries. No extra data, new image features, pretrained or deep-learning models, or AutoML were allowed. All components here, including the nearest-neighbour index, are built within those rules.

## Team

Group 19 (team Deepcut), IIIT Delhi:

- **Ammar Jamil**
- **Sara Gupta**
- **Manyata Mathur**
