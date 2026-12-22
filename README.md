# srikarsai-hub-square-one
# Square One: Task 1 (Chess Elo prediction)
**Name:** <Ravipati Srikar Sai>  |  **Roll number:** <260102075>

## Overview
Predicts white_elo and black_elo from the move sequences and game metadata.
- Cleaning: merged 1,500 duplicate game_ids, normalised ~20 result spellings and messy time controls, rebuilt num_moves, handled provisional ("?") Elos and removed fake values.
- Features: every game replayed with python-chess (captures, checks, castling, material swings, hanging pieces, mobility, phases, openings).
- Models: TF-IDF/Ridge views and a GRU as out-of-fold features, then LightGBM (L1) with a mean/gap + direct blend; 5-fold GroupKFold CV.
- Results: CV MAE 152.39 (median baseline ~247); Kaggle public score 147.70.

## How to run
Open task1/solution.ipynb in Google Colab, put train.csv, test.csv and sample_submission.csv in Drive/"Colab Notebooks" (or edit `folder` in the first cell), choose a T4 GPU runtime and Run all. Replay features and NN predictions are cached in Drive; if they are missing the notebook recomputes them (the GRU needs the GPU).
