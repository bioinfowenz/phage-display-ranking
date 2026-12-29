# Ranking gains in antibody phage display diminish beyond known sequence neighborhoods

[Supplementary Data 1](Supplementary_Data_1.zip) contains 174 summary tables for Figures 1–6 and Supplementary Figures S1–S6, together with aggregate bootstrap data and a Python script that recalculates 23 statistical estimates.

## Reproduce the reported comparisons

Use Python 3.10 or later in a clean environment. After downloading the archive and [checksum file](SHA256SUMS.txt), verify the archive, extract it and run the script.

```sh
shasum -a 256 -c SHA256SUMS.txt
unzip Supplementary_Data_1.zip
cd Supplementary_Data_1
python -m pip install -r requirements.txt
python reproduce.py
```

Compare `recalculated.csv` with `expected_results.csv`. Small floating-point differences can occur across environments. The calculation runs offline once NumPy is installed.

| Manuscript location | What to check |
| --- | --- |
| Figure 2F | Paired differences in AUROC gain across evaluation sets |
| Figure 3B,C | Two crossing points and the distance between them |
| Figure 3G and Supplementary Figure S3J | Matched comparisons before and after restricting the test set to sequences detected in the input |
| Figures 4 and 5, Supplementary Table S4 | Full-pool and within-group shortlists in `tables/Fig4_5/`. These tables are supplied for inspection. |

## Scope and sources

The calculations use aggregate counts and ranking statistics from fixed models, folds and bootstrap draws. The archive excludes raw reads, individual antibody sequences, individual predictions, model weights and training code. It supports verification of selected results without retraining the models.

The enclosed `README.md` describes the estimands, units and valid-draw criteria. Use `table_index.csv` to locate individual tables. The files `sample_map.csv` and `source_files.csv` identify source records, samples and file checksums. The original records are available from [Zenodo 7084268](https://zenodo.org/records/7084268), [Zenodo 7935862](https://zenodo.org/records/7935862), [Zenodo 15707494](https://zenodo.org/records/15707494), [ENA SRP158510](https://www.ebi.ac.uk/ena/browser/view/SRP158510) and [antibody-2019](https://github.com/gifford-lab/antibody-2019/tree/3388463f76b9f5ec506eea72687376bed535b311). Each source retains its own terms of use.
