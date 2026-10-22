# Animal Behaviour Analysis

Machine learning project for analyzing and classifying animal behaviour using the KABR dataset.

## Dataset — KABR

**KABR (Kudu Animal Behaviour Recognition)** is the primary dataset used in this project.

### Basic information

* **Dataset:** KABR
* **Source:** Imageomics / Hugging Face
* **Total frames:** 1,139,893
* **Training frames:** 849,872
* **Validation frames:** 290,021
* **Behaviour classes:** 8
* The dataset consists of image frames grouped into video/sequence IDs.
* Sequence lengths are variable.
* Annotations are provided through `train.csv` and `val.csv`.

### Behaviour classes

| ID | Behaviour  |
| -: | ---------- |
|  0 | Walk       |
|  1 | Graze      |
|  2 | Browse     |
|  3 | Head Up    |
|  4 | Auto-Groom |
|  5 | Trot       |
|  6 | Run        |
|  7 | Occluded   |

### Initial observations

* The annotations are **frame-level**, with each row containing:

  * original video ID
  * video ID
  * frame ID
  * image path
  * behaviour label
* Frames belonging to the same video/sequence do not necessarily have the same label.
* Label analysis showed:

  * 8,566 sequences with 1 unique label
  * 1,099 sequences with 2 unique labels
  * 54 sequences with 3 unique labels
  * 2 sequences with 4 unique labels
* Therefore, temporal information is potentially important for behaviour recognition.
* The dataset should not be treated as a simple independent-image classification problem without further investigation.

### Dataset files used

```text
data/kabr/annotation/
├── classes.json
├── train.csv
├── val.csv
└── distribution.xlsx
```

## Project Notes

This README will also serve as a running research notebook.

Important observations, experimental decisions, results, and references will be added here as the project develops. These notes will later help with writing the research paper.

## References

* KABR dataset: Imageomics, KABR.
* Original dataset documentation and annotations should be consulted when writing the final paper.

