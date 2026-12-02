# Architecture: TV Show Grouping Notebook

This notebook is the whole system. There is no app, database, or API. One CSV goes in. Four result dictionaries, a dendrogram, and written answers come out. Later tasks read only objects built earlier in the same top-to-bottom run.

Source of truth for rules, keys, and reference numbers: `problemstatement.md`.

---

## Runtime

| Piece | Choice |
|---|---|
| Host | Google Colab, fresh runtime |
| Input | `netflix_title.csv` only (the brief name `netflix_titles.csv` is the same catalogue) |
| Libraries | pandas, NumPy, scikit-learn, SciPy, Matplotlib |
| Seed | `SEED = 42` on every sample and every `KMeans` |
| K-Means | `KMeans(n_clusters=..., n_init=10, random_state=42)` |
| Hierarchy | Ward linkage only (`method="ward"` / `linkage="ward"`) |
| Group ids | `by_size` after every reported labelling. Group 0 is the largest. |

Nothing is saved to disk between tasks. State lives in notebook variables.

---

## Pipeline

```mermaid
flowchart TD
    csv["netflix_title.csv<br/>7,787 titles"]
    setup["Setup<br/>SEED, level, by_size, FEATURES"]
    shows["shows<br/>2,408 rows, raw features"]
    rawKm["K-Means k=4<br/>unscaled"]
    X["X<br/>StandardScaler, 5 columns"]
    elbow["Elbow k=1..8"]
    k["chosen_k in 3,4,5,6"]
    km["K-Means on X<br/>labels_km"]
    names["Profiles on raw columns<br/>Kids TV share after fit"]
    sample["40-row sample of X<br/>random_state=42"]
    tree["Ward linkage + dendrogram"]
    ward["AgglomerativeClustering<br/>on all of X"]
    cross["Cross table<br/>rows K-Means, columns Ward"]
    four["Scaler on 4 columns<br/>no n_countries"]
    answer["Answer 4"]

    csv --> setup --> shows
    shows --> rawKm
    shows --> X
    X --> elbow --> k
    X --> km
    k --> km
    km --> names
    shows --> names
    X --> sample --> tree
    X --> ward
    k --> tree
    k --> ward
    km --> cross
    ward --> cross
    shows --> four
    k --> four
    names --> answer
    cross --> answer
    four --> answer
    elbow --> answer
```

Three questions from the brief map onto the stages:

| Question | Stage |
|---|---|
| Do the shows fall into natural groups? | Task 1 builds `X`. Task 2 fits K-Means on it. |
| How many groups, and what are they? | Elbow chooses `k`. Profiles and the Kids' TV share name the groups. |
| Do two methods agree, and what can the team trust? | Task 3 compares labels. Task 4 drops `n_countries` and writes the recommendation. |

---

## Shared objects

These are created once and reused. Do not rebuild them with different filters later.

| Name | Shape | Role |
|---|---|---|
| `level` | dict of rating → 0..3 | Kids 0, parental guidance 1, teens 2, adults 3. `UR` and `NR` count as adult. |
| `FEATURES` | 5 names | `seasons`, `release_year`, `maturity`, `n_genres`, `n_countries` |
| `shows` | 2,408 × columns | TV shows after the rating drop, index reset to `0 .. 2407` |
| `X` | `(2408, 5)` float array | `StandardScaler` fit on `shows[FEATURES]` only |
| `chosen_k` | one of 3, 4, 5, 6 | Locked in Task 2. Tasks 3 and 4 read this variable. They do not pick a new k. |

`by_size` is the only relabelling function. It sorts cluster ids by `value_counts` (largest first) and remaps them to `0, 1, 2, ...`. Every size list, profile row, Kids' TV percentage, and cross-table axis uses these remapped ids.

### Row contract

`shows` and `X` stay in the same order for the rest of the notebook.

- Build features, drop missing `maturity`, `reset_index(drop=True)`, then fit the scaler.
- `X[i]` is the scaled row of `shows.iloc[i]`.
- `shows.sample(40, random_state=42)` returns positions that index `X` directly: `X[sample.index]`.
- Profiles average `shows[FEATURES]`, grouped by labels. They do not average `X`. Averages of scaled columns are near zero and cannot name a group.

### What is allowed into a model

| Field | In the model | After the model |
|---|---|---|
| Five numeric features | Yes, as `X` | Profiles use the raw versions |
| Genre tag names in `listed_in` | No | `"Kids' TV"` substring, Task 2 only, for a percentage |
| `title`, cast, director, description, `date_added` | No | Titles may be printed as examples |
| `n_countries` | Yes in Tasks 1–3 | Removed in Task 4, on a new scaler |

The Kids' TV flag is computed from `listed_in` after labels exist. It is not a sixth column of `X`.

---

## Feature build

Start from all 7,787 rows. Keep `type == "TV Show"` (2,410). Then:

| Feature | Source | Rule |
|---|---|---|
| `seasons` | `duration` | First number, as float. `"4 Seasons"` → `4.0`. Median 1.0, max 16.0. |
| `maturity` | `rating` via `level` | Drop the two shows with no rating. 2,408 rows remain. Reset the index again. |
| `n_genres` | `listed_in` | Count of commas plus one. |
| `n_countries` | `country` | Count of commas plus one. A missing country is 1, not 0. 277 TV shows have no country. |
| `release_year` | `release_year` | Used as stored. |

`release_year` sits near 2000. The other four features are small integers. Euclidean distance sums squared gaps, so an unscaled fit is almost a sort by year. Task 1 proves that with a 4-group K-Means on the raw matrix, then replaces that matrix with `X`.

Scaling checks stored in `results_1`:

- `scaled_means_all_zero`: each column of `X` is about 0 (`np.allclose` on the means).
- `scaled_spreads_all_one`: each column of `X` is about 1 (`np.allclose` on the standard deviations).

Tasks 2 and 3 call `fit` only on `X`. The unscaled 4-group run is diagnostic. Its labels are not reused.

---

## Task modules

Each task is a notebook section: code, one `print` of its results dict, then the answer cells. Keys below are the contract. Values come from the run, not from typed constants.

### Task 1 — Prepare

**In:** CSV. **Out:** `shows`, `X`, `results_1`.

1. Filter and engineer features.
2. `KMeans(n_clusters=4, n_init=10, random_state=42)` on `shows[FEATURES]` (not on `X`). Relabel with `by_size`. Record sizes. Centres may be printed for the written answers. They are not a results key.
3. `X = StandardScaler().fit_transform(shows[FEATURES])`.

`results_1` keys: `tv_shows`, `shows_kept`, `seasons_median`, `seasons_max`, `unscaled_group_sizes`, `scaled_means_all_zero`, `scaled_spreads_all_one`.

Answers 1.7 and 1.8 explain which raw column dominates, and what scaling changes.

### Task 2 — K-Means groups

**In:** `shows`, `X`. **Out:** `chosen_k`, `labels_km`, `results_2`.

1. For `k` in 1..8, fit K-Means on `X` and store `round(inertia)`. Eight fits, not one fit with eight interpretations.
2. Set `chosen_k` to 3, 4, 5, or 6. The elbow has no single sharp corner. The choice is a judgement, then it is fixed.
3. Fit K-Means on `X` with `chosen_k`. `labels_km = by_size(...)`.
4. Group `shows` by `labels_km`. Mean of each feature, 1 decimal, largest group first. That list of lists is `group_profiles`. Order inside each inner list is the `FEATURES` order.
5. For each group, percent of rows whose `listed_in` contains `"Kids' TV"`, 1 decimal.

`results_2` keys: `elbow_inertia_k1_to_k8`, `chosen_k`, `kmeans_group_sizes`, `group_profiles`, `kids_tag_pct_by_group`.

`labels_km` stays in memory for the Task 3 cross table. Do not refit K-Means in Task 3.

### Task 3 — Hierarchical groups and comparison

**In:** `shows`, `X`, `chosen_k`, `labels_km`. **Out:** dendrogram, `labels_ward`, `results_3`.

Two Ward runs share the method and the k. They do not share the rows.

| Run | Rows | Tool | Purpose |
|---|---|---|---|
| Sample tree | `X[sample.index]`, 40 rows, `random_state=42` | `scipy.cluster.hierarchy.linkage` then `dendrogram` and `fcluster(..., criterion="maxclust")` | Picture of the merges. Last join height is `links[-1, 2]`. |
| Full tree | all 2,408 rows of `X` | `AgglomerativeClustering(n_clusters=chosen_k, linkage="ward")` | Labels for every show. |

`fcluster` and `AgglomerativeClustering` both get `chosen_k`. Sample sizes and full sizes are different objects. The sample cut does not label the catalogue.

`labels_ward = by_size(full fit labels)`.

Cross table: `pd.crosstab(labels_km, labels_ward)` with K-Means as rows and Ward as columns, both already in `by_size` order. Store it as a list of lists. A large diagonal cell is agreement. A row spread across several columns is a K-Means group that Ward split.

`results_3` keys: `last_join_height`, `sample_cut_sizes`, `ward_group_sizes`, `cross_table`.

The last-join height does not depend on k. It is the top merge of the 40-point tree.

### Task 4 — Sensitivity and recommendation

**In:** `shows`, `chosen_k`, plus the elbow, profiles, and cross table already printed. **Out:** `results_4`, Answer 4.

This fit does not slice `X`. Dropping a column of an already scaled matrix would leave the other columns scaled with a mean and spread that included `n_countries`.

1. `FEATURES_4 = ["seasons", "release_year", "maturity", "n_genres"]`.
2. `X4 = StandardScaler().fit_transform(shows[FEATURES_4])`.
3. K-Means with `chosen_k` on `X4`, then `by_size`. Record sizes only.

`results_4` key: `kmeans_sizes_without_n_countries`.

Answer 4 (about 120 words) reads those sizes next to `kmeans_group_sizes`, names one use of one group from the Task 2 profile, states one thing the groups cannot support (no viewing data, no true genre taxonomy), and judges how sharp the groups are from the elbow, the cross table, or both.

---

## Notebook layout

```text
Setup
  imports, SEED, level, by_size, FEATURES
Task 1
  filter → features → unscaled 4-means → StandardScaler → X
  print(results_1)
  Answer 1.7, Answer 1.8
Task 2
  elbow → chosen_k → labels_km → profiles → Kids' TV %
  print(results_2)
  Answer 2.2, Answer 2.6, Answer 2.8
Task 3
  sample → linkage → dendrogram → fcluster
  AgglomerativeClustering on X → cross table
  print(results_3)
  Answer 3.2, Answer 3.6, Answer 3.7
Task 4
  new scaler on four columns → K-Means → sizes
  print(results_4)
  Answer 4
```

Each results cell is a dictionary built from variables in the cells above it, then `print`ed. The printed numbers and the sentences have to describe the same run.

---

## Invariants

A wrong number almost always breaks one of these.

1. TV shows only, then drop unmapped ratings, then reset the index before scaling. Expected counts: 2410, then 2408.
2. Missing country contributes 1 to `n_countries`, not a dropped row and not 0.
3. One `X`, fit once in Task 1, reused in Tasks 2 and 3. Task 4 fits a second scaler on four columns.
4. One `chosen_k` after the elbow. The same integer goes to K-Means, `fcluster`, `AgglomerativeClustering`, and the four-feature refit.
5. `by_size` on every size, profile, percentage, and both axes of the cross table.
6. Sample uses `random_state=42` and indexes `X` with `sample.index` after the index reset.
7. Genre names never enter `X` or `X4`.
8. No second data file, no pickled model, no hard-coded result lists. If a printed size does not match the reference for your k, fix the pipeline. Do not paste the reference into the dictionary.
