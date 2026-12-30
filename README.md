# Wellness Prediction from Wearable Data using Small Language Models

Predicting a person's daily **stress** and **readiness** from Fitbit data and self-reports with small open language models.

B.Tech Final Year Project, Netaji Subhas University of Technology.

## Overview

The project studies how well small models handle wearable data, using:

- Zero-shot and few-shot prompting
- Pooled QLoRA fine-tuning
- Per-user personalisation
- A ReAct-style tool-calling agent

## Dataset

[PMData](https://datasets.simula.no/pmdata/): Fitbit sensor data and self-reported wellness logs from 16 participants over about 5 months. The dataset must be downloaded separately.

- **Inputs:** 14 days of steps, calories, resting heart rate and sleep, plus self-reported context such as mood
- **Targets:** stress (1–5) and readiness (0–10)
- **Split:** chronological for each user, with about the first 80% for training and the last 20% for evaluation

## Method

**Fine-tuning.** QLoRA on `google/gemma-4-E2B-it` and `google/gemma-4-E4B-it` (4-bit NF4, rank 16, alpha 32, dropout 0.05).

1. A pooled adapter is trained on stress and readiness data from all participants.
2. A copy of that adapter is then trained for one more epoch on each user's own data.

**Tool-calling agent.** The model fetches sensor statistics through time-gated tools that only see data recorded before the prediction time.

- **Arm A:** sensor tools only
- **Arm B:** sensor tools plus the user's past scores from the training period

## Results

Mean Absolute Error (lower is better) for Gemma 4 E2B. Macro averages each user's MAE; micro pools all predictions.

| Method | Readiness (macro / micro) |
|---|---|
| Zero-shot | 1.561 |
| Few-shot | 2.194 |
| Pooled QLoRA | 1.304 |
| Personalised LoRA | **1.071** / 1.160 |
| Agent, Arm A | 1.190 / 1.313 |
| Agent, Arm B | 1.166 / 1.299 |

Personalised LoRA reached a stress MAE of **0.365 macro / 0.404 micro**.

## Future Work

A time-series encoder and adapter that feeds sensor embeddings directly into the model, replacing text serialisation.

## Team

- Hriday Patney (2023UCA1811)
- Aditi Verma (2023UCD2129)
- Yashika Tomar (2023UCD2116)

**Supervisor:** Dr. M.P.S. Bhatia, Dept. of Computer Science Engineering
