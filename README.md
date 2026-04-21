# Replication Code

**Paper:** *Bipartisan amidst Partisan Divide: The Logic of Ideological Pragmatism in Contemporary U.S. Elite Politics*

---

## Overview

This repository hosts the replication materials for the paper. Code and data files will be added incrementally as the project progresses.

## Contents

### `gpt_partisan_classification_overtime.py`

Implements the dynamic classification of congressional bill topics used in the paper's main analysis. Each of the 20 Comparative Agendas Project (CAP) policy topics is classified as partisan or non-partisan for each of the 26 Congresses from the 93rd (1973–74) through the 118th (2023–24), yielding a 520-cell (congress × topic) panel of partisanship labels.

The script applies three prompting strategies in parallel to every cell — a minimal-framing prompt with no formal definition, a prompt scaffolded by a researcher-authored definition, and a prompt scaffolded by an LLM-generated definition — and resolves final labels by majority vote. Reliability is evaluated along three dimensions: inter-method agreement (Cohen's κ across prompting conditions), classification stability (modal ratio across repeated runs under a fixed condition), and face validity (directional consistency with theoretical expectations at anchor congresses). Each congress × topic cell is assigned a confidence tier (high, medium, low) based on the number of prompting strategies that agree with the majority label; the main analytical sample retains only high-confidence cells.

**Input.** `PAP_topics_1-21_codebook_2019_p5-64.csv` (topic labels and codebook descriptions; not yet included in this repository).

**Outputs.** Full classification panel, pairwise agreement statistics, stability panels by prompting condition, congress-to-congress transition log, face validity check, and the high-confidence sample.

**Requirements.** Python ≥ 3.10 with `openai`, `pandas`, `numpy`, and `scikit-learn`. An OpenAI API key must be set as the `OPENAI_API_KEY` environment variable. A complete run issues 4,680 API calls (26 congresses × 3 conditions × [1 + 3 stability runs] × 20 topics).

## Status

Additional scripts for dataset construction, main regression analyses, and figure generation will be released in subsequent commits.

## Contact

For questions about replication, please open an issue on this repository.