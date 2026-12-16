# Git Workflow & Team Contribution Guide

## Branching & PR Rules
- Default branch: `main` (protected). Integration branch: `develop` (protected).
- Never push directly to `main` or `develop`.
- Create a feature branch from `develop`: `feature/<task-name>`, `refactor/<task-name>`, or `docs/<task-name>`.
- Every PR must target `base: develop` (except the final release PR from `develop` to `main`).
- At least **1 reviewer** from the team must approve every PR before merging (use **Merge commit** only; never squash or delete branches).
- Do not commit `data/*.csv` files. Keep `outputs/` tracked for deployment artifacts.

## Daily Workflow
```bash
git checkout develop && git pull
git checkout -b feature/<short-name>
# make changes
git add <files>
git commit -m "feat(scope): short description"
git push -u origin feature/<short-name>
Team Roles & Branches (S1–S8)
S1: Repo Setup, Pipeline Split, Requirements/Tests, Report Intro, Final README (feature/repo-setup, refactor/split-pipeline, feature/requirements-tests, docs/report-intro, docs/readme) | Reviewer: S8

S2: Data Cleaning & Feature Engineering (feature/data-cleaning, feature/feature-engineering) | Reviewer: S3

S3: Exploratory Data Analysis (feature/eda) | Reviewer: S2

S4: Preprocessing, Split & LR/DT Training (feature/preprocessing-split, feature/train-lr-dt) | Reviewer: S5

S5: KNN, NB, RF & GB Training (feature/train-knn-nb, feature/train-rf-gb) | Reviewer: S4

S6: Model Evaluation & Comparison (feature/evaluation) | Reviewer: S4

S7: Streamlit Web App & Deployment (feature/web-app, feature/deployment) | Reviewer: S1

S8: Final Report & Final Checks (docs/report, docs/final-checks) | Reviewer: S7