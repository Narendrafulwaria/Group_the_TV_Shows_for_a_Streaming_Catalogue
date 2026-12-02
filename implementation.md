# Implementation: TV Show Grouping Notebook

Build one Google Colab notebook and run it top to bottom. Rules, keys, and reference numbers live in `problemstatement.md`. Data flow and invariants live in `architecture.md`. This file is the cell-by-cell build.

Create `tv_show_groups.ipynb`. Upload `netflix_title.csv` and read that filename. The movie notebook is a teaching sample. Do not copy its movie filters or its four-feature list into this notebook.

Write the answer cells yourself after the numbers print. Each answer below says what must be in it. Do not paste a finished paragraph from this file into the notebook.

---

## How to work

1. Add the cells in the order below. Run each cell before writing the next.
2. Keep `shows` and `X` in the same row order for the whole notebook.
3. Store results in variables, then put those variables into the dictionary. Do not type the reference numbers into `results_*`.
4. After each RESULTS cell, compare the printout to the reference table in `problemstatement.md` for your `chosen_k`.
5. `by_size` runs on every label array you report. Group 0 is the largest group.

Shared state at the end of the notebook:

| Variable | Set in | Used by |
|---|---|---|
| `shows` | Task 1 | Tasks 2, 3, 4 |
| `X` | Task 1 | Tasks 2 and 3 |
| `chosen_k` | Task 2 | Tasks 3 and 4 |
| `labels_km` | Task 2 | Task 3 cross table |
| `labels_ward` | Task 3 | Task 3 cross table |

---

## Cell 1 — Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

SEED = 42
FEATURES = ["seasons", "release_year", "maturity", "n_genres", "n_countries"]

level = {
    "TV-Y": 0, "TV-Y7": 0, "TV-Y7-FV": 0, "G": 0, "TV-G": 0,
    "PG": 1, "TV-PG": 1,
    "PG-13": 2, "TV-14": 2,
    "R": 3, "TV-MA": 3, "NC-17": 3, "UR": 3, "NR": 3,
}

def by_size(labels):
    order = pd.Series(labels).value_counts().index
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).values

def sizes_of(labels):
    """Largest group first. Labels must already be from by_size."""
    return pd.Series(labels).value_counts().sort_index().tolist()
```

`sizes_of` is safe only after `by_size`, because `sort_index` then lists group 0, group 1, and so on.

---

## Task 1 — Prepare the TV shows

### Cell 2 — Filter and features

```python
raw = pd.read_csv("netflix_title.csv")
tv = raw[raw["type"] == "TV Show"].copy()
tv_shows = int(len(tv))

tv["seasons"] = tv["duration"].str.extract(r"(\d+)").astype(float)
tv["maturity"] = tv["rating"].map(level)
tv["n_genres"] = tv["listed_in"].str.count(",") + 1
tv["n_countries"] = tv["country"].fillna("").str.count(",") + 1

shows = tv.dropna(subset=["maturity"]).reset_index(drop=True)
shows_kept = int(len(shows))

seasons_median = float(shows["seasons"].median())
seasons_max = float(shows["seasons"].max())
```

Checks before you continue:

- `tv_shows` is 2410. `shows_kept` is 2408.
- `seasons_median` is 1.0. `seasons_max` is 16.0.
- `shows.index` is `0 .. 2407`.
- A blank `country` becomes `n_countries` 1, because `fillna("")` has zero commas.
- `maturity` has no nulls. Genre names are still in `listed_in` and are not in `FEATURES`.

### Cell 3 — Unscaled K-Means (k = 4)

This fit uses the raw five columns. It is a demonstration. Tasks 2 and 3 do not reuse these labels.

```python
raw_labels = by_size(
    KMeans(n_clusters=4, n_init=10, random_state=SEED).fit_predict(shows[FEATURES])
)
unscaled_group_sizes = sizes_of(raw_labels)

print(unscaled_group_sizes)
print(shows.groupby(raw_labels)[FEATURES].mean().round(1))
```

Print centres with the groupby above. `KMeans.cluster_centers_[i]` still follows the model's original label `i`, and `by_size` has changed those ids. The groupby mean is the centre in the original units, in largest-group-first order. Use that table when you write Answer 1.7.

Expected sizes: `[1785, 518, 95, 10]`.

### Cell 4 — Scale

```python
X = StandardScaler().fit_transform(shows[FEATURES])

scaled_means_all_zero = bool(np.allclose(X.mean(axis=0), 0, atol=1e-6))
scaled_spreads_all_one = bool(np.allclose(X.std(axis=0), 1, atol=1e-6))
```

Use NumPy `mean` and `std` (ddof 0). That matches `StandardScaler`. Pandas `.std()` divides by `n - 1` and will fail the spread check.

`X.shape` is `(2408, 5)`. Leave this array as-is. Do not scale again in Task 2 or Task 3.

### Cell 5 — `results_1`

```python
results_1 = {
    "tv_shows": tv_shows,
    "shows_kept": shows_kept,
    "seasons_median": seasons_median,
    "seasons_max": seasons_max,
    "unscaled_group_sizes": unscaled_group_sizes,
    "scaled_means_all_zero": scaled_means_all_zero,
    "scaled_spreads_all_one": scaled_spreads_all_one,
}
print(results_1)
```

### Answers 1.7 and 1.8

Two to three sentences each, from the centre table you printed.

- **1.7.** Name the column that separates the unscaled groups. Point at the centre values. Say why a column whose numbers are around 2000 swamps columns whose numbers are about 1 to 16.
- **1.8.** Say what `StandardScaler` does to each column, and why Tasks 2 to 4 fit on `X`.

---

## Task 2 — K-Means

### Cell 6 — Elbow

Fit eight separate models on `X`.

```python
elbow_inertia_k1_to_k8 = []
for k in range(1, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    elbow_inertia_k1_to_k8.append(int(round(km.inertia_)))

print(elbow_inertia_k1_to_k8)
```

Reference, ±1 on each value: `12040, 9427, 7980, 6553, 5586, 4679, 4260, 3936`.

### Cell 7 — Choose k and fit

```python
chosen_k = 4  # change to 3, 5, or 6 if that is your judgement

labels_km = by_size(
    KMeans(n_clusters=chosen_k, n_init=10, random_state=SEED).fit_predict(X)
)
shows["kmeans"] = labels_km
kmeans_group_sizes = sizes_of(labels_km)
print(chosen_k, kmeans_group_sizes)
```

`chosen_k = 4` is a placeholder so the cell runs. Replace it with the k you defend in Answer 2.2, then run every later cell again. Sizes must match this row:

| `chosen_k` | `kmeans_group_sizes` |
|---|---|
| 3 | 1602, 643, 163 |
| 4 | 1586, 596, 160, 66 |
| 5 | 1060, 603, 530, 149, 66 |
| 6 | 1059, 592, 511, 137, 66, 43 |

### Cell 8 — Profiles and Kids' TV share

Averages come from `shows[FEATURES]`, the unscaled numbers. The Kids' TV flag is computed after `labels_km` exists. It is not a column of `X`.

```python
profile = (
    shows.groupby("kmeans")[FEATURES]
    .mean()
    .round(1)
    .sort_index()
)
group_profiles = profile.values.tolist()

kids_tag_pct_by_group = (
    shows.groupby("kmeans")["listed_in"]
    .apply(lambda s: s.str.contains("Kids' TV", regex=False).mean() * 100)
    .round(1)
    .sort_index()
    .tolist()
)

print(profile.assign(shows=kmeans_group_sizes))
print(kids_tag_pct_by_group)
```

`group_profiles[i]` is `[seasons, release_year, maturity, n_genres, n_countries]` for group `i`. Release year may sit ±0.2 from the instructor reference. Every other profile value and each Kids' TV percent may sit ±0.1.

### Cell 9 — `results_2`

```python
results_2 = {
    "elbow_inertia_k1_to_k8": elbow_inertia_k1_to_k8,
    "chosen_k": chosen_k,
    "kmeans_group_sizes": kmeans_group_sizes,
    "group_profiles": group_profiles,
    "kids_tag_pct_by_group": kids_tag_pct_by_group,
}
print(results_2)
```

### Answers 2.2, 2.6, and 2.8

- **2.2.** Say whether the inertia plot has a sharp corner. State `chosen_k` and why you picked it from the falling inertia and the size table.
- **2.6.** One plain-language name per group. For each name, cite seasons, year, maturity, genre count, country count, and the Kids' TV share when it supports the name. Largest group first.
- **2.8.** Explain K-Means in your own words. Use **centre** and **nearest**.

---

## Task 3 — Hierarchical clustering

### Cell 10 — 40-show tree

`shows` was reset in Task 1, so `sample.index` selects the matching rows of `X`.

```python
sample = shows.sample(40, random_state=SEED)
links = linkage(X[sample.index], method="ward")

plt.figure(figsize=(12, 5))
dendrogram(links)
plt.title("Ward dendrogram, 40 TV shows")
plt.xlabel("show")
plt.ylabel("join height")
plt.tight_layout()
plt.show()

last_join_height = round(float(links[-1, 2]), 2)
print(last_join_height)
```

`last_join_height` is about 9.38 (±0.02) for any `chosen_k`. It is the top merge of this 40-row tree.

### Cell 11 — Cut the sample

```python
sample_labels = by_size(fcluster(links, chosen_k, criterion="maxclust"))
sample_cut_sizes = sizes_of(sample_labels)
print(sample_cut_sizes)
```

| `chosen_k` | `sample_cut_sizes` |
|---|---|
| 3 | 24, 11, 5 |
| 4 | 19, 11, 5, 5 |
| 5 | 19, 10, 5, 5, 1 |
| 6 | 19, 10, 5, 3, 2, 1 |

`fcluster` returns labels that start at 1. `by_size` remaps them. The sample cut does not label the other 2,368 shows.

### Cell 12 — Ward on every show

```python
labels_ward = by_size(
    AgglomerativeClustering(n_clusters=chosen_k, linkage="ward").fit_predict(X)
)
shows["ward"] = labels_ward
ward_group_sizes = sizes_of(labels_ward)
print(ward_group_sizes)
```

| `chosen_k` | `ward_group_sizes` |
|---|---|
| 3 | 1167, 1009, 232 |
| 4 | 1167, 1009, 167, 65 |
| 5 | 1167, 585, 424, 167, 65 |
| 6 | 1167, 585, 424, 140, 65, 27 |

These sizes will differ from `kmeans_group_sizes`. That difference is what Answer 3.6 discusses.

### Cell 13 — Cross table

Rows are K-Means groups. Columns are Ward groups. Both series are already `by_size` labels.

```python
cross = pd.crosstab(
    pd.Series(labels_km, name="kmeans"),
    pd.Series(labels_ward, name="ward"),
)
cross_table = cross.loc[range(chosen_k), range(chosen_k)].values.tolist()
print(cross)
```

Each row sums to that K-Means group’s size. Each column sums to that Ward group’s size. The whole table sums to 2408.

### Cell 14 — `results_3`

```python
results_3 = {
    "last_join_height": last_join_height,
    "sample_cut_sizes": sample_cut_sizes,
    "ward_group_sizes": ward_group_sizes,
    "cross_table": cross_table,
}
print(results_3)
```

### Answers 3.2, 3.6, and 3.7

- **3.2.** Say what a join height measures, and what the highest join (your `last_join_height`) means for the 40-show tree.
- **3.6.** From your printed cross table, name one place the methods put the same shows together and one place they do not. Quote the cell counts.
- **3.7.** Explain hierarchical clustering in your own words: each step joins the two closest clusters, and the tree is cut into `chosen_k` groups.

---

## Task 4 — Four columns and the recommendation

Fit a new scaler on four columns. Do not drop a column from `X`. The five-column scaler used the mean and spread of `n_countries` when it scaled the other four.

### Cell 15 — Refit

```python
FEATURES_4 = ["seasons", "release_year", "maturity", "n_genres"]
X4 = StandardScaler().fit_transform(shows[FEATURES_4])

labels_4 = by_size(
    KMeans(n_clusters=chosen_k, n_init=10, random_state=SEED).fit_predict(X4)
)
kmeans_sizes_without_n_countries = sizes_of(labels_4)
print(kmeans_group_sizes)
print(kmeans_sizes_without_n_countries)
```

| `chosen_k` | sizes without `n_countries` |
|---|---|
| 3 | 1614, 629, 165 |
| 4 | 1594, 593, 162, 59 |
| 5 | 1080, 602, 536, 133, 57 |
| 6 | 602, 594, 536, 487, 133, 56 |

### Cell 16 — `results_4`

```python
results_4 = {
    "kmeans_sizes_without_n_countries": kmeans_sizes_without_n_countries,
}
print(results_4)
```

### Answer 4

About 120 words. Include all of these, using numbers this notebook printed:

- One use, tied to one named group from Answer 2.6.
- One thing the groups cannot tell the team. The catalogue has no watch counts, and these groups are not a genre taxonomy.
- One number from your own output as evidence.
- Whether removing `n_countries` changed the sizes, by comparing the two lists you printed in Cell 15.
- How sharp or fuzzy the groups are, from the elbow, the cross table, or both.

Do not write that Netflix uses these groups or that they are the true categories.

---

## Self-check before you submit

Run the notebook once more from the first cell on a fresh runtime. Then confirm:

| Check | Pass |
|---|---|
| Only `netflix_title.csv` is read | One `read_csv` |
| `results_1` … `results_4` keys | Match `problemstatement.md` exactly |
| Printed output above each RESULTS cell | Same numbers as the dictionary |
| `chosen_k` | One value in {3, 4, 5, 6}, used in Tasks 2, 3, and 4 |
| Sizes | Match the row for that k in the brief |
| Dendrogram | Visible in the saved notebook |
| Answers | 1.7, 1.8, 2.2, 2.6, 2.8, 3.2, 3.6, 3.7, 4 |
| Genre names | Absent from `X` and `X4` |

If a size is wrong, fix the cell that builds it and run from that cell downward. Do not edit the dictionary by hand.

### Failures that move the reference numbers

| What went wrong | What you see |
|---|---|
| Movies left in `shows` | `tv_shows` is not 2410 |
| Rows with a missing rating kept | `shows_kept` is not 2408 |
| Index not reset before `X` | Sample height is not ~9.38, or `X[sample.index]` raises |
| Blank country counted as 0, or those rows dropped | Profiles and sizes drift |
| K-Means fit on raw columns in Task 2 | Sizes are not the k-table |
| `X` sliced to four columns in Task 4 | k = 6 sizes especially will miss |
| `by_size` skipped | Largest group is not first |
| `fcluster` cut with a height instead of `maxclust` | Sample sizes miss |
| Kids' TV column included in `FEATURES` | Elbow and sizes miss |
| `random_state` or `n_init` changed | Elbow, sizes, or the sample tree move |

---

## Suggested markdown headings

```text
# Group the TV Shows for a Streaming Catalogue
## Setup
## Task 1 · Prepare the TV shows
### Answer 1.7
### Answer 1.8
## Task 2 · Group the shows with K-Means
### Answer 2.2
### Answer 2.6
### Answer 2.8
## Task 3 · Hierarchical clustering
### Answer 3.2
### Answer 3.6
### Answer 3.7
## Task 4 · Recommendation
### Answer 4
```

Put each RESULTS `print` in the task section, above the answer headings for that task.
