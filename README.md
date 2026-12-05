# Clean_CSS

Official repository for the EMNLP 2024 paper:

**[Enhancing Data Quality through Simple De-duplication: Navigating Responsible Computational Social Science Research](https://aclanthology.org/2024.emnlp-main.694/)**  
Yida Mu, Mali Jin, Xingyi Song, and Nikolaos Aletras  
*Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP 2024)*

[ACL Anthology](https://aclanthology.org/2024.emnlp-main.694/) | [arXiv](https://arxiv.org/abs/2410.03545) | [Google Scholar](https://scholar.google.co.uk/citations?view_op=view_citation&hl=en&user=WuS2yawAAAAJ&sortby=pubdate&citation_for_view=WuS2yawAAAAJ:u5HHmVD_uO8C)

## Overview

Research in Natural Language Processing (NLP) for Computational Social Science (CSS) heavily relies on social media datasets to study socio-linguistic phenomena in online communities. In this work, we conduct an in-depth examination of **20 widely used NLP for CSS datasets** and uncover varying—and often substantial—levels of data duplication across them.

Key takeaways:
- **Data Leakage & Label Inconsistencies:** Unmanaged exact and near-duplicate samples across train/validation/test splits cause data leakage and contradictory annotations, compromising model reliability.
- **Overestimated SOTA Performance:** Data duplication inflates reported performance metrics, leading to overestimation of how well models generalize in real-world scenarios.
- **Responsible CSS Protocols:** We advocate for simple, systematic de-duplication as a standard baseline step and propose protocols and best practices for responsible social media dataset creation and evaluation.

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
