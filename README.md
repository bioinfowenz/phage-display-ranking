# Sequence neighborhoods and the interpretation of ranking gains in antibody phage display

This repository contains the core analysis code and [Supplementary Data 1](Supplementary_Data_1.zip). The two replicate screens are BSA and ranibizumab. The code reconstructs component assignments, test folds and paired training controls, refits the primary CNNs and calculates the main AUROC and shortlist comparisons. The archive supplies 183 summary tables for Figures 1–6 and Supplementary Figures S1–S6.

## Quick check from saved summaries

Use Python 3.12 in a clean environment. From the repository root, verify the distribution and run the archived comparisons. The quick check needs only NumPy.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python -m pip install numpy==1.26.4
unzip Supplementary_Data_1.zip
python Supplementary_Data_1/reproduce.py
python check_fig2e_4i.py
python check_screens.py --output psr_comparisons.csv
~~~

Compare the 23 estimates in recalculated.csv with expected_results.csv in the extracted directory. This check starts with fixed scores summarized within folds and includes the paired AUROC contrasts in Fig. 2F, the crossings in Fig. 3B,C and the matched contrasts in Fig. 3G and Supplementary Fig. S3J.

[check_fig2e_4i.py](check_fig2e_4i.py) reads the original ZIP directly. It recalculates the Fig. 2E contrast and paired interval from fold-level counts and changes in concordant pairs. For Fig. 4I it reconstructs full-pool hit and overlap counts from the shared, lost and added groups and checks them against the full-pool table. This quick check uses saved summaries. To regenerate both panels from individual predictions, follow the steps below.

## Checks for Figures 1, 2, 3 and 6 and Supplementary Table S5

The script `check_screens.py` reads aggregate tables and paired bootstrap differences. It checks the counts below, recalculates the three-screen and reduced-screen contrasts, and can export the results with `--output psr_comparisons.csv`. It does not need network access. Paths below start at the root of the unpacked archive.

| Question | Source and interpretation |
| --- | --- |
| Were the TGF-β test positives new to the reference? | `tables/Fig1/TGFb_batch_overlap.csv` gives the A labels for sequences listed in B before any exclusion. All 19,205 B positives occur in A, including 778 labelled negative in A. `tables/Fig1/overlap.csv` distinguishes published and assay-excluded counts. |
| Which reads support these labels? | `tables/Fig1/detection_by_batch.csv` counts detection in either round by batch. The rows with rule `reads` correspond to Supplementary Table S3B. Of the B positives, 19,140 were detected only in A, 62 in both batches and 3 in neither. The available reads cannot establish why the records differ. |
| Could batch B affect assay exclusions? | `tables/Fig6/34_exclusion_graph.csv` compares training set membership after rebuilding the exclusion graph. Only batch A supplied TGF-β training labels. Dropping batch B changed no training memberships. Omitting both TGF-β batches also left the BSA and BV training sets unchanged. |
| How was read depth controlled? | `tables/Fig1/S1f_depth_draws.csv` records 50 sorted gaps per source, in fractions. Rank indexes order statistics, not paired replicates. The gap is the positive fraction among test sequences with a direct neighbor minus the fraction among those without one. Each draw used 273,499 reads. Mock round 3 used all reads. |
| How variable were training gains? | `tables/Fig2/main_B_runs.csv` reports Matched (left), Purge (right) and the paired gain for each seed. Ranges over runs and bootstrap intervals quantify different sources of variation. |
| Which AVIDa-hIL6 tests were filtered? | `tables/Fig3/AVIDa_test_sets.csv` gives both length windows. For each, subtract exact early matches from the late set, then apply Input and Total5 separately. |
| What is the numerator in Fig. 6A? | `tables/Fig6/33_fc_concordance.csv` counts within-target pairs in which the Fc binder scored higher, tied or scored lower than the anti-id binder. The AUROC is (higher + 0.5 × equal) / pairs. There were 142 higher scores and no ties in 209 comparisons of 41 antibodies. |
| What changes when a screen is omitted? | `tables/Fig6/23_screens.csv` gives point estimates. `31_screen_contrasts.csv` gives model differences and paired 95% intervals for Supplementary Fig. S6I and Table S5. `32_psr_lists.csv` counts PSR failures at the high and low ends of each list. The latter two files are in the same directory. |

For each subset of screens, each model assigns the highest of its retained calibrated scores to each of the same 482 antibody combinations (88 PSR failures in the cohort, 461 clusters). The models remain fixed. In `draws/PSR_screen_differences.npz`, the rows of `delta_auc` and `delta_ap` follow `screens`. Column 0 gives the observed difference (composition minus CNN). Columns 1–2,000 are differences from matched cluster bootstrap samples. The script recomputes point differences from the two model estimates and takes percentiles 2.5 and 97.5 of the paired differences. In its CSV output, high and low counts are the numbers of failures among the K highest and K lowest scores. The export uses the archived counts, without reranking individual antibodies. The low-end results for reduced screen sets are exploratory. The Fc comparisons in Fig. 6I use a different endpoint and contrast (CNN after omission minus CNN with all three screens).

### Optional check against the public source tables

From the repository root, place the original `data.zip` and `00Library_Biophysics_486Abs(1).csv` listed below in `source/`. Run `python check_screens.py --source source`. This uses `prepare.py` to reconstruct the exclusion graph, checks both public files against the recorded SHA-256 digests, and compares the published A and B labels before exclusions. It does not reprocess FASTQ files. No sequences or single-antibody scores are written.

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
python check_fig2e_4i.py --work work
~~~

`prepare.py`, `fit.py` and `analyse.py` write to `work/` by default. For a different directory, pass the same `--out DIR` to each and use `--work DIR` for the read-only check. Use a fresh output directory when changing inputs. If predictions are already available, rerun only the last two commands. Adding `--points-only` to `analyse.py` skips its 2,000 bootstrap draws. The check then compares only point estimates and list counts with the regenerated outputs. The scripts never upload generated files.

1. [prepare.py](prepare.py) verifies the public inputs, excludes assay-linked components and exact reference matches, then builds connected components from single substitutions between equal-length CDR-H3 sequences. It assigns whole components to folds and constructs Matched and Purge training sets. Each paired deletion is checked for exact length-by-label balance. Training cluster sizes are matched where feasible.
2. [fit.py](fit.py) runs 130 deterministic CPU fits. The original reference supplies five Full models and five runs of each training control per test fold and screen. Filtered references supply five Full models per screen and filter. Training never uses test labels. Test labels enter the original fold balancing and outcome evaluation. Runs use seeds 261221–261225. Exact scores may vary across CPU architectures and software builds.
3. [analyse.py](analyse.py) computes fold-local concordance with half credit for ties. It averages across paired runs, resamples original test components within folds and compares gains in the same draws. For shortlists it ranks the five-run mean Full scores in the same filtered test pool before and after reference filtering and refitting. Stable D requires disconnection in both graphs. Verification checks saved reference values after computing the estimates.

## Finding the values in Figs. 2E, 4I and 5B

### Figure 2E · Ranking gain within each pair type

In `work/gains.csv`, select `mode=sequence`. N–D pairs compare a positive with a direct training neighbor to a negative disconnected from the reference set. Within each test fold, divide the Matched minus Purge change in correctly ordered pairs by the number of pairs in the corresponding group. Average the two groups' rates using the same weights, proportional to **all** positive–negative pairs in each fold. Repeat this calculation in each paired bootstrap draw.

| Metric | Meaning | Unit |
| --- | --- | --- |
| `ND_common_pp` | Gain for N–D pairs | Percentage points |
| `other_common_pp` | Gain for all eight other types pooled within each fold | Percentage points |
| `gap_common_pp` | Figure 2E contrast, N–D gain minus the other pairs' gain | Percentage points |
| `ND_minus_others` | N–D contribution to total gain minus the combined contribution of the other pairs | AUROC units |

For BSA the Fig. 2E contrast is **0.03 percentage points** (95% CI −2.18 to 0.91). For ranibizumab it is **11.23 percentage points** (6.31 to 15.49). The contribution differences are 0.0179 and 0.1310 AUROC units, respectively. They depend on the frequency of each pair type. In the ZIP, `tables/Fig2/main_E_statistics.csv` uses the same three `_pp` names and labels the contribution difference `ND_minus_rest_contribution`. Observed fold counts and weights are in `tables/Fig2/main_E_by_fold.csv`.

### Figures 4I and 5B · Which lists overlap?

In `work/shortlists.csv`, select the screen and pool, then set `K=12` and `omitted=0` for the five-run mean. Suffix 0 denotes test-only filtering and suffix 1 denotes reference filtering and refitting. Both rankings use the same candidates within each pool.

| Selection | Before and after hit counts | Number of sequences in both lists |
| --- | --- | --- |
| Full pool (Fig. 4I) | `hits0`, `hits1` | `shared` |
| Select K sequences within stable D (Fig. 5B) | `D_only0`, `D_only1` | `shared_D` |

For ranibizumab S5, the full-pool top 12 share **3** sequences, whereas the two lists selected within stable D share **7**. The stable-D-only lists each contain 10 hits at K = 12. At K = 6, 24 and 48, their hit counts change from 6 to 5, 12 to 10 and 14 to 11, respectively. In Pre1 at K = 12, the full-pool lists each contain 12 hits and the stable-D-only hit count falls from 11 to 4.

The Fig. 4I tiles use `shared_hits`, `lost_hits` and `added_hits`. Each of the lost and added groups contains `K - shared` sequences. The ZIP records the full-pool overlap as `shared_seq` in `tables/10_full_pool.csv` and as `shared` in `tables/Fig4_5/lists/02_leave_one_out.csv`. The latter also includes `shared_D`. Group sizes and hits are in `tables/Fig4_5/lists/03_by_membership.csv`. The Fig. 5B budget comparisons are in `tables/Fig4_5/5B_budgets.csv`.

## Audit files and definitions

| Output | Interpretation |
| --- | --- |
| `work/*/reference.csv` and `test.csv` | Zero-based ordinals in the eligible original reference and test lists, each sorted lexicographically. The first 20 hexadecimal characters of the SHA-256 digest of each sequence identify rows. Unlinked reference components have fold −1. |
| `work/*/deletions.csv` and `design.npz` | Component IDs, counts and labels by arm, fold and seed. The design contains the exact reference deletion masks and test indices. Component numbers are local to one graph. |
| work/gains.csv | Overall, D–D and F–F gains, paired differences, within-fold pair fractions and contributions. Metrics ending in `_pp` use percentage points. Other metrics use AUROC units or fractions. Filter on `overall`, `DD` and `overall_minus_DD` for Fig. 2I. |
| work/shortlists.csv | Four budgets and six run combinations for each screen and pool. `omitted=1` through `5` drops one paired run. The `slots` and `D_in_pool` columns count stable D selections and hits in the full list. The `old_at_new` column uses the refitted allocation. |

In Fig. 2I, sequence and cluster refer to the original test set. Each original test cluster receives total weight one under cluster weighting. Pre1 restricts only the test observations after resampling, with the original graph and fitted models. In Fig. 5B, Pre1 and S5 define separate candidate pools. Each pool remains fixed as the reference is filtered and the model is refitted. These are retrospective comparisons.

[eligibility.npz](eligibility.npz) contains eight Boolean vectors ordered like the original sorted sequence lists. Pre1 requires a qualifying round 2 read. S5 requires at least five qualifying reads across rounds 2 and 3. Both apply the same design filter. The extended workflow below regenerates these vectors. No raw reads, individual antibody sequences, per-sequence scores or fitted weights are distributed here.

## From public inputs to read filters, AVIDa-hIL6 and counterselection

The optional [extended workflow](workflows/run.py) adds the read-level audits, the temporal AVIDa-hIL6 comparisons and the independent Fc and polyspecificity reagent (PSR) analyses. Use a fresh environment with Python 3.12. The CPU runs were checked with Python 3.12.2, NumPy 1.26.4 and PyTorch 2.5.1. Different numerical libraries or hardware can change tied or nearly tied rankings.

### Input layout

Choose a directory called `public` outside the output tree. Populate it using the relative paths in [files.csv](workflows/files.csv). This manifest lists each file, SHA-256 digest and source. For a source containing `::`, extract the named archive member to the indicated destination. The [raw read archive](https://zenodo.org/records/7084268/files/raw_data.zip) is hosted with the D1 data. Leave other archives compressed. The runner checks the entire manifest even when only one analysis is selected. It never downloads files or writes to the input directory. Use only these files in each dataset folder.

- D1 and D3. From [Zenodo 7084268](https://zenodo.org/records/7084268), retain `data.zip`, extract `data/TableS1.csv` for D3 and place the ten named FASTQs from `raw_data.zip` in `D1_Saksena/core`. The historical [counterselection archive](https://zenodo.org/records/6625278) is checked for provenance.
- D2. Use the enrichment file linked above and the four [ENA SRP158510](https://www.ebi.ac.uk/ena/browser/view/SRP158510) FASTQs in [runs.csv](workflows/runs.csv).
- D4. Get the assay table, key workbook and ROBO2N table listed in the manifest from [Zenodo 15707494](https://zenodo.org/records/15707494). Use the original file names.
- D6. Place the intact `libtable.tar.gz` from [Zenodo 7935862](https://zenodo.org/records/7935862) in `D6_AVIDa_hIL6`.

### Commands and validation

Run from the repository root. Replace `public` with your input directory. The full run uses CPU workers and writes only local derived outputs to a separate working directory. Do not use Python optimization flags because the workflows include assertions.

~~~sh
python -m pip install -r workflows/requirements.txt
python workflows/run.py verify public
python workflows/run.py all public --out work/extended --workers 4
~~~

To rerun one module, replace `all` with `reads`, `vhh` or `counter`. Use a clean output directory for each new analysis. The worker flag controls the two fitting pools. Read counting uses four workers.

| Module | Checks and expected output |
| --- | --- |
| reads | Counts ten D1 and four D2 FASTQs and verifies every entry of all eight eligibility vectors. The regenerated `eligibility.npz` must match the saved inputs to the primary analysis, which is run separately using the commands above. |
| vhh | Reconstructs the visit split, exclusions, matched deletions and five paired CNN fits per fold. In `vhh/temporal/scores`, Temporal has 9,914 rows. Range18, Range18Support5 and Range18Pre1 have 7,931, 2,686 and 5,205 rows. Support5 and Pre1 on the full length range remain in the eligibility audit even when fold matching fails. These are independently trained VHH models. |
| counter | Excludes components linked to the assay sets, trains and calibrates each screen, locks scores before outcome linkage, and evaluates 41 classifiable Fc calls and 482 binary PSR calls. The pipeline retains all light-chain pairings. It writes local `counter`, `fig6` and `screen_checks` directories. The last stage checks all seven screen subsets against files 31 and 32 in the Fig6 data folder and compares the point estimates and 2,000 paired bootstrap draws for both metrics. |

For example, in the three-screen PSR comparison, the composition model identifies nine failures among the twelve highest scores and the CNN identifies zero. Both retain one failure among the twelve lowest scores. The filtered phage shortlists use retrospective screening labels, not prospective affinity measurements.

The scripts reproduce the stated computations and provide numerical checks. They do not regenerate the journal artwork or every exploratory analysis from raw data. The submitted figures use lowercase panel labels. Earlier panel names in the archived files identify the same panels irrespective of case. External datasets remain subject to their original terms. This repository is publicly readable. No separate software reuse licence is attached.
