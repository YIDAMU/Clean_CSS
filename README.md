# Clean_CSS

Official repository for the EMNLP 2024 paper:

**[Enhancing Data Quality through Simple De-duplication: Navigating Responsible Computational Social Science Research](https://aclanthology.org/2024.emnlp-main.694/)**  
Yida Mu, Mali Jin, Xingyi Song, and Nikolaos Aletras  
*Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP 2024)*

[ACL Anthology](https://aclanthology.org/2024.emnlp-main.694/) | [arXiv](https://arxiv.org/abs/2410.03545)

## Overview

Research in Natural Language Processing (NLP) for Computational Social Science (CSS) heavily relies on social media datasets to study socio-linguistic phenomena in online communities. In this work, we conduct an in-depth examination of widely used NLP for CSS datasets and uncover varying—and often substantial—levels of data duplication across them.

Key takeaways:
- **Data Leakage & Label Inconsistencies:** Unmanaged exact and near-duplicate samples across train/validation/test splits cause data leakage and contradictory annotations, compromising model reliability.
- **Overestimated SOTA Performance:** Data duplication inflates reported performance metrics, leading to overestimation of how well models generalize in real-world scenarios.
- **Responsible CSS Protocols:** We advocate for simple, systematic de-duplication as a standard baseline step and propose protocols and best practices for responsible social media dataset creation and evaluation.

## Dataset

All preprocessed datasets are stored in the [`all_dataset/`](all_dataset/) directory (19 CSV files covering English Twitter and Chinese Weibo CSS benchmarks):

- **English (Twitter):** `bragging.csv`, `complaints.csv`, `cotfas.csv`, `funta.csv`, `hateval.csv`, `olid.csv`, `pheme.csv`, `pstance.csv`, `rumoreval.csv`, `sarcastic.csv`, `semeval2016.csv`, `talat.csv`, `TBO.csv`, `TEsentiment.csv`, `tw15.csv`, `tw16.csv`, `us_election.csv`
- **Chinese (Weibo):** `stannker.csv`, `wb16.csv`

Each CSV contains the cleaned text (`clean`), numeric class labels (`labels`), and near-duplicate metadata (`close_match`, `similar_30`).

## Usage

### 1. Install Dependencies

```bash
pip install numpy pandas scikit-learn simpletransformers
```

### 2. Run Experiments

Evaluate all datasets in `all_dataset/` with cross-split de-duplication enabled (using `vinai/bertweet-base` for English datasets and `bert-base-chinese` for Chinese datasets across seeds `443`, `4396`, and `2200`):

```bash
python run.py --data_dir all_dataset
```

Run on a single dataset:

```bash
python run.py --data_dir all_dataset --dataset bragging.csv
```

Run without train–test de-duplication (raw baseline):

```bash
python run.py --data_dir all_dataset --no_dedup --output_dir outputs/raw_baseline
```

## Citation

If you find this paper or resource helpful in your research, please cite:

```bibtex
@inproceedings{mu-etal-2024-enhancing,
    title = "Enhancing Data Quality through Simple De-duplication: Navigating Responsible Computational Social Science Research",
    author = "Mu, Yida  and
      Jin, Mali  and
      Song, Xingyi  and
      Aletras, Nikolaos",
    editor = "Al-Onaizan, Yaser  and
      Bansal, Mohit  and
      Chen, Yun-Nung",
    booktitle = "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.emnlp-main.694/",
    doi = "10.18653/v1/2024.emnlp-main.694",
    pages = "12477--12492",
}
```
