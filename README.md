# How sequence neighborhoods shape measured ranking gains in antibody phage display

This repository contains the core analysis code and [Supplementary Data 1](Supplementary_Data_1.zip). The two replicate screens are BSA and ranibizumab. The code reconstructs component assignments, test folds and paired training controls, refits the primary CNNs and calculates the main AUROC and shortlist comparisons. The archive supplies 176 summary tables for Figures 1–6 and Supplementary Figures S1–S6.

## Quick check from saved summaries

Use Python 3.12 in a clean environment. From the repository root, verify the distribution and run the archived comparisons. The quick check needs only NumPy.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python -m pip install numpy==1.26.4
unzip Supplementary_Data_1.zip
python Supplementary_Data_1/reproduce.py
~~~

Compare the 23 estimates in recalculated.csv with expected_results.csv in the extracted directory. This check starts with fixed scores summarized within folds and includes the paired AUROC contrasts in Fig. 2F, the crossings in Fig. 3B,C and the matched contrasts in Fig. 3G and Supplementary Fig. S3J.

## Rebuild the two replicate screens

Keep the original ZIP in the repository root. Place the following three published files, without renaming or extracting them, in a directory called `source`. Checksums and sample identifiers are in source_files.csv and sample_map.csv inside Supplementary Data 1.

| File | Source and purpose |
| --- | --- |
| [data.zip](https://zenodo.org/records/7084268/files/data.zip?download=1) | BSA reference and test tables and the 48 assay antibodies in Table S1, [Zenodo 7084268](https://zenodo.org/records/7084268) |
| [R2R3_enrichment_replicates_I_II.csv](https://raw.githubusercontent.com/gifford-lab/antibody-2019/3388463f76b9f5ec506eea72687376bed535b311/data/training%20data/R2R3_enrichment_replicates_I_II.csv) | Published replicate I and II enrichment for ranibizumab at a fixed [antibody-2019 revision](https://github.com/gifford-lab/antibody-2019/tree/3388463f76b9f5ec506eea72687376bed535b311) |
| [00Library_Biophysics_486Abs(1).csv](https://zenodo.org/records/15707494/files/00Library_Biophysics_486Abs%281%29.csv?download=1) | Independent assay cohort for component exclusions, [Zenodo 15707494](https://zenodo.org/records/15707494) |

~~~sh
python -m pip install -r requirements.txt
python prepare.py source
python fit.py --workers 2
python analyse.py --verify
~~~

All commands write to `work/` by default. Use the same `--out` directory for each command. The scripts never upload generated files. Use a fresh output directory when changing any inputs. Reuse the score files to run the last command without refitting. The optional `--points-only` flag skips the 2,000 bootstrap draws.

1. [prepare.py](prepare.py) verifies the public inputs, excludes assay-linked components and exact reference matches, then builds connected components from single substitutions between equal-length CDR-H3 sequences. It assigns whole components to folds and constructs Matched and Purge training sets. Each paired deletion is checked for exact length-by-label balance. Training cluster sizes are matched where feasible.
2. [fit.py](fit.py) runs 130 deterministic CPU fits. The original reference supplies five Full models and five runs of each training control per test fold and screen. Filtered references supply five Full models per screen and filter. Training never uses test labels. Test labels enter the original fold balancing and outcome evaluation. Runs use seeds 261221–261225. Exact scores may vary across CPU architectures and software builds.
3. [analyse.py](analyse.py) computes fold-local concordance with half credit for ties. It averages across paired runs, resamples original test components within folds and compares gains in the same draws. For shortlists it ranks the five-run mean Full scores in the same filtered test pool before and after reference filtering and refitting. Stable D requires disconnection in both graphs. Verification checks saved reference values after computing the estimates.

## Audit files and definitions

| Output | Interpretation |
| --- | --- |
| work/*/reference.csv and test.csv | Zero-based ordinals in the eligible original reference and test lists, each sorted lexicographically. The first 20 hexadecimal characters of the SHA-256 digest of each sequence identify rows. Unlinked reference components have fold −1. |
| work/*/deletions.csv and design.npz | Component IDs, counts and labels by arm, fold and seed. The design contains the exact reference deletion masks and test indices. Component numbers are local to one graph. |
| work/gains.csv | Overall, D–D and F–F gains, paired differences, within-fold pair fractions and contributions. Each row uses AUROC units or fractions. Filter on overall, DD and overall_minus_DD for Fig. 2I. |
| work/shortlists.csv | Four budgets and six run combinations for each screen and pool. Use K = 12 and omitted = 0 for Fig. 5B. Omitted = 1–5 drops one paired run. Suffixes 0 and 1 denote test-only filtering and refitting. The D_only columns fix the within-D budget at K. The old_at_new column uses the refitted allocation. |

In Fig. 2I, sequence and cluster refer to the original test set. Each original test cluster receives total weight one under cluster weighting. Pre1 restricts only the test observations after resampling, with the original graph and fitted models. In Fig. 5B, Pre1 and S5 define separate candidate pools. Each pool remains fixed as the reference is filtered and the model is refitted. These are retrospective comparisons.

[eligibility.npz](eligibility.npz) contains eight Boolean arrays, one for each screen, filter and side. They follow the original sorted lists above. Pre1 requires a qualifying round 2 read and S5 requires at least five combined round 2 and 3 reads, with the manuscript quality and design filters applied. These indicators preserve the original read-processing outputs. The code begins with the public sequence tables and these indicators. It does not reprocess raw reads or refit the AVIDa-hIL6 or counterselection models. No individual sequences, model scores or fitted weights are distributed here. The other source records include [ENA SRP158510](https://www.ebi.ac.uk/ena/browser/view/SRP158510) and [Zenodo 7935862](https://zenodo.org/records/7935862). Original data remain subject to their respective terms.
