# Group the TV Shows for a Streaming Catalogue

**Total marks: 100.** One deliverable: a single completed notebook (`.ipynb`), run top to bottom with every output visible.

The teaching notebook `movie_groups_2hr_instructor.ipynb` shows the same kind of work on **movies** (runtime in minutes, four features). This project does that work on **TV shows** (seasons, five features) and is graded against the numbers in this brief. Do not submit the movie notebook. Write your own code, numbers, and sentences.

---

## Scenario

You have joined the catalogue team of a streaming service in the style of Netflix. Its TV shows are still an unsorted list of about 2,400 titles, and nobody has tagged them by hand. The head of the catalogue has three open questions.

1. **Do the TV shows fall into a few natural groups?** Build groups only from numbers about each show. No hand labels. No genre names as features.
2. **How many groups make sense, and what are they?** The number of groups is a judgement. Choose it, defend it, and name every group from its numbers.
3. **Can two methods agree, and what should the team trust?** Say which groups are solid, which are fuzzy, and what the groups can and cannot be used for.

Answer all three in one connected notebook. Each task uses only numbers computed in an earlier task or in its own cells.

The data is a public snapshot of a streaming catalogue. It lists what was available, not what anyone watched, and it is not what Netflix uses inside. Netflix is only the setting for the decisions. Do not claim that Netflix uses these groups or that they are the true categories.

---

## Submission rules

| Rule | What it means |
|---|---|
| One file | The completed notebook only. No screenshots, PDFs, slides, video, or audio. |
| Textual results | Numbers printed by your code, plus sentences you write. The dendrogram is part of the working. |
| Tools | Google Colab and the free libraries pandas, NumPy, scikit-learn, SciPy, and Matplotlib. No paid or account-gated service. |
| Versions | Reference numbers were checked on pandas 2.2.3 and 3.0.5 with scikit-learn 1.6.1 and 1.9.1. Any recent version in that range is fine. |
| Your own work | Library docs are fine. The code, the numbers, and the written answers must be yours. Copied or near-identical written answers are reported. |
| Reproducibility | The notebook must run top to bottom on a fresh Colab runtime using only the catalogue CSV. |
| Pinned settings | Use `random_state=42` and `n_init=10` wherever this brief names them. |
| Choice of k | Choose **k from 3, 4, 5, or 6**, and use that **same k** in Tasks 2, 3, and 4. You are graded against the reference for the k you chose. |
| Pass bands | Numbers marked **exact** must match exactly. Numbers with a tolerance come from the pinned configuration. Group numbers are fixed by `by_size` (group 0 is the largest). If a number is outside its band, check the code first. |

**Local file name.** This folder has `netflix_title.csv` (7,787 rows). The brief calls the file `netflix_titles.csv`. Use this file. If you upload it to Colab, keep the name your code reads consistent with the path in the notebook.

---

## Notebook layout

One notebook, one section per task, in order. Each section has:

1. Your code.
2. A **RESULTS** cell: a Python dictionary printed with `print`.
3. Written answers in markdown cells headed with the answer number (for example `Answer 2.6`).

Name the dictionaries `results_1`, `results_2`, `results_3`, and `results_4`. Keys must match the tables below exactly. Fill them with numbers your own code computed. The printed output above each RESULTS cell must show the same numbers.

Shapes that are easy to get wrong:

- `group_profiles` is a list with one list per group, **largest group first**: `[seasons, release_year, maturity, n_genres, n_countries]`, each rounded to 1 decimal.
- `kids_tag_pct_by_group` and `kmeans_group_sizes` have one value per group, largest group first.
- `cross_table` is a list of lists: **rows are K-Means groups, columns are hierarchical groups**.

The notebook must contain Task 1 to 4 code, the dendrogram, the four RESULTS cells, and written answers **1.7, 1.8, 2.2, 2.6, 2.8, 3.2, 3.6, 3.7, and 4**.

---

## Data

| File | Rows | What it is |
|---|---|---|
| `netflix_title.csv` | 7,787 | The catalogue. **2,410** of them are TV shows. You use the TV shows only. |

Columns you use:

| Column | Role |
|---|---|
| `type` | `TV Show` or `Movie`. Keep `type == "TV Show"`. |
| `title` | Show name. Useful when you talk about groups. Not a feature. |
| `release_year` | Year the title was released. A feature, as a number. |
| `rating` | Age rating. Two TV shows have none. Map it to `maturity`, then drop those two. |
| `duration` | For TV shows, text such as `4 Seasons`. Turn the number into `seasons`. |
| `listed_in` | Comma-separated genre tags. Count them as `n_genres`. Do **not** feed the tag names into the model. The `"Kids' TV"` tag is used only afterwards, to help name the groups. |
| `country` | Comma-separated countries. **277** TV shows have none. Count them as `n_countries`. |

Other columns (`show_id`, `director`, `cast`, `date_added`, `description`) are not features.

---

## Pinned definitions

Use these exactly.

```python
SEED = 42
FEATURES = ["seasons", "release_year", "maturity", "n_genres", "n_countries"]

level = {
    "TV-Y": 0, "TV-Y7": 0, "TV-Y7-FV": 0, "G": 0, "TV-G": 0,  # 0 = kids
    "PG": 1, "TV-PG": 1,                                      # 1 = parental guidance
    "PG-13": 2, "TV-14": 2,                                   # 2 = teens
    "R": 3, "TV-MA": 3, "NC-17": 3, "UR": 3, "NR": 3,         # 3 = adults (not rated counts as adult)
}

def by_size(labels):
    order = pd.Series(labels).value_counts().index
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).values
```

Feature rules:

1. Keep `type == "TV Show"` and reset the index.
2. `seasons` = the number in `duration`, as a float (`"4 Seasons"` → `4.0`).
3. `maturity` = `rating` mapped with `level`. Drop shows with no rating, then reset the index. That leaves **2,408** shows.
4. `n_genres` = number of commas in `listed_in`, plus one.
5. `n_countries` = number of commas in `country`, plus one. A show with no country counts as **1**.
6. Genre tag **names** are never used to build the groups.
7. All K-Means runs use `KMeans(n_clusters=..., n_init=10, random_state=42)`.
8. Hierarchical clustering uses `method="ward"` / `linkage="ward"`.
9. After every clustering fit that you report, renumber labels with `by_size` so group 0 is the largest.

How this differs from the movie notebook:

| | Movies (sample notebook) | TV shows (this project) |
|---|---|---|
| Rows kept | Movies, then a runtime window | `type == "TV Show"`, then drop missing ratings |
| Length feature | `minutes` from `"93 min"` | `seasons` from `"4 Seasons"` |
| Feature list | `minutes`, `release_year`, `maturity`, `n_genres` | those four ideas, with seasons instead of minutes, **plus `n_countries`** |
| Tag used only after clustering | genre names are not features | `"Kids' TV"` share per group, for naming only |
| Second method | Ward hierarchical clustering | same idea, plus a 40-show dendrogram sample |

---

## Task 1 · Prepare the TV shows (25 marks)

Turn the catalogue into a trustworthy table of five columns and show why scaling is needed. Tasks 2 to 4 use the scaled table `X` you build here.

### Steps

1. Read the catalogue CSV. Keep the TV shows. Build `seasons`, `maturity`, `n_genres`, and `n_countries` as defined above. Drop shows with no age rating. Reset the index.
2. Run K-Means with **4 groups** on the **unscaled** five columns. Print the group centres and the sizes (largest first, via `by_size`).
3. Scale the five columns with `StandardScaler` and keep the scaled array as `X`.
4. Fill `results_1`.
5. Write **Answer 1.7** and **Answer 1.8** (two to three sentences each): which column is deciding the unscaled groups and why that is a problem, and how scaling fixes it.

### `results_1` keys

| Key | Reference | Tolerance |
|---|---|---|
| `tv_shows` | 2410 | exact |
| `shows_kept` | 2408 | exact |
| `seasons_median` | 1.0 | exact |
| `seasons_max` | 16.0 | exact |
| `unscaled_group_sizes` | `[1785, 518, 95, 10]` | exact |
| `scaled_means_all_zero` | `True` | exact |
| `scaled_spreads_all_one` | `True` | exact |

`scaled_means_all_zero` is true when every column of `X` has mean about 0. `scaled_spreads_all_one` is true when every column of `X` has standard deviation about 1. Check with a small tolerance in code (for example `np.allclose`), then store the boolean.

What you should notice before you write 1.7: `release_year` is around 2000 while `seasons`, `maturity`, `n_genres`, and `n_countries` are small integers. Distance adds the columns together, so the column with the biggest raw numbers dominates the unscaled centres. Scaling re-measures each column as steps above or below its own average.

---

## Task 2 · Group the shows with K-Means (25 marks)

Choose the number of groups, build the groups, and name them from their numbers.

### Steps

1. Elbow table: inertia of K-Means on `X` for **k = 1 to 8**, each inertia rounded to a whole number.
2. Choose your **k** (3, 4, 5, or 6). Fit K-Means on `X`. Number the groups with `by_size`.
3. Profile table: the average of each of the five **original** (unscaled) columns per group, rounded to 1 decimal, and the number of shows. Keep the original shows table aligned with `X` so you can average the raw features, not the scaled ones.
4. Only now use a tag: for each group, the share (%) of shows whose `listed_in` contains `"Kids' TV"`, to 1 decimal. Largest group first.
5. Fill `results_2`.
6. Write:
   - **Answer 2.2** — Is there a sharp corner on the elbow? Which k did you choose, and why?
   - **Answer 2.6** — A plain-language name for every group, with the numbers that justify it (seasons, year, maturity, genre count, country count, and the Kids' TV share where it helps).
   - **Answer 2.8** — In your own words, how K-Means builds its groups. Use the words **centre** and **nearest**.

### `results_2` keys

| Key | Reference | Tolerance |
|---|---|---|
| `elbow_inertia_k1_to_k8` | 12040, 9427, 7980, 6553, 5586, 4679, 4260, 3936 | ±1 each |
| `chosen_k` | 3, 4, 5, or 6 | must be one of these |
| `kmeans_group_sizes` | see the table by k | exact |
| `group_profiles` | graded against the instructor reference for your k | ±0.1 per value; release year ±0.2 |
| `kids_tag_pct_by_group` | graded against the instructor reference for your k | ±0.1 |

`elbow_inertia_k1_to_k8` is eight whole numbers, k = 1 through k = 8.

K-Means sizes (largest first) once you have locked k:

| k | `kmeans_group_sizes` |
|---|---|
| 3 | 1602, 643, 163 |
| 4 | 1586, 596, 160, 66 |
| 5 | 1060, 603, 530, 149, 66 |
| 6 | 1059, 592, 511, 137, 66, 43 |

There is no single sharp elbow. The inertia keeps falling. You still have to pick one k in {3, 4, 5, 6} and use it everywhere after this task. Say that honestly in Answer 2.2.

---

## Task 3 · Grow the groups step by step with hierarchical clustering (25 marks)

Build the same kind of groups a second way and compare the two honestly.

### Steps

1. `sample = shows.sample(40, random_state=42)`. Use **its rows of `X`**: `X[sample.index]`. The index must still match the scaled matrix. If you reset the index after building `X`, sampling by `.index` still lines up only if `X` is in the same row order as `shows`.
2. Build the tree with `linkage(..., method="ward")`. Draw the dendrogram. Record the height of the **last join** (the top merge). That height is `links[-1, 2]`.
3. Cut the sample tree into your **k** groups with `fcluster(links, k, criterion="maxclust")`. Record the sizes, largest first.
4. On **all** shows, run `AgglomerativeClustering(n_clusters=k, linkage="ward")` on `X`. Number its groups with `by_size`.
5. Cross-tabulate the K-Means groups (rows) against the hierarchical groups (columns). Both label sets must already be `by_size` labels, so row 0 and column 0 are each method's largest group.
6. Fill `results_3`.
7. Write:
   - **Answer 3.2** — What the height of a join means, and what the highest join means.
   - **Answer 3.6** — One group both methods agree on, and one where they disagree, with numbers from your own cross table.
   - **Answer 3.7** — In your own words, how hierarchical clustering builds groups step by step.

### `results_3` keys

| Key | Reference | Tolerance |
|---|---|---|
| `last_join_height` | 9.38 | ±0.02 |
| `sample_cut_sizes` | see the table by k | exact |
| `ward_group_sizes` | see the table by k | exact |
| `cross_table` | graded against the instructor reference for your k | exact |

| k | Sample cut (40 shows) | Ward sizes (all 2,408 shows) |
|---|---|---|
| 3 | 24, 11, 5 | 1167, 1009, 232 |
| 4 | 19, 11, 5, 5 | 1167, 1009, 167, 65 |
| 5 | 19, 10, 5, 5, 1 | 1167, 585, 424, 167, 65 |
| 6 | 19, 10, 5, 3, 2, 1 | 1167, 585, 424, 140, 65, 27 |

`last_join_height` does not depend on k. It is the top of the 40-show Ward tree. Round it in a way that lands near 9.38 (one or two decimals is enough if it stays inside ±0.02).

The two size lists will not match each other, and they will not match the K-Means sizes. That disagreement is the point of Answer 3.6. Read your cross table: a high number on the diagonal means that K-Means group and that Ward group contain many of the same shows; a number spread across a row means that K-Means group was split by the other method.

---

## Task 4 · Recommendation for the catalogue team (25 marks)

Turn the groups into a decision, and state what they cannot support.

### Steps

1. Run K-Means again with **your k** on the **four** columns only: `seasons`, `release_year`, `maturity`, `n_genres`. Leave out `n_countries`. Scale those four columns the same way (`StandardScaler` fit on these four only, not by slicing five-column `X`). Record the sizes, largest first, via `by_size`.
2. Fill `results_4`.
3. Write **Answer 4**, about **120 words**. It must do all of the following:
   - Name **one use** tied to **one specific group**.
   - Name **one thing the groups cannot tell the team**.
   - Back a point with a **number from your own output**.
   - Say whether adding `n_countries` changed the groups, using the sizes from your own output (Task 2 sizes vs Task 4 sizes).
   - Say how sharp or fuzzy the groups are, using the elbow, the disagreement between the methods, or both.
   - Do not claim that Netflix uses these groups or that they are the true categories.

### `results_4` keys

| Key | Reference | Tolerance |
|---|---|---|
| `kmeans_sizes_without_n_countries` | see the table by k | exact |

| k | K-Means sizes without `n_countries` |
|---|---|
| 3 | 1614, 629, 165 |
| 4 | 1594, 593, 162, 59 |
| 5 | 1080, 602, 536, 133, 57 |
| 6 | 602, 594, 536, 487, 133, 56 |

For k = 3, 4, and 5 the sizes barely move when `n_countries` is removed. For k = 6 they move a lot. Use the pair of size lists for **your** k in Answer 4.

---

## Marks

| Task | Marks |
|---|---|
| 1 · Prepare the TV shows | 25 |
| 2 · Group the shows with K-Means | 25 |
| 3 · Grow the groups with hierarchical clustering | 25 |
| 4 · Recommendation for the catalogue team | 25 |
| **Total** | **100** |

Each task is graded line by line on three things:

1. Numbers that match the reference **and** your own printed output.
2. Written answers that explain the idea correctly in your own words.
3. Consistency between your code, your numbers, and your written answers.

A line is awarded in full or not at all.

---

## What “done” looks like

Before you submit, the notebook should:

- Run from a fresh runtime, top to bottom, with only the catalogue CSV.
- Print `results_1` … `results_4` with the exact keys above.
- Use one k everywhere after you choose it, and `by_size` on every reported labelling.
- Show the 40-show dendrogram.
- Include Answers 1.7, 1.8, 2.2, 2.6, 2.8, 3.2, 3.6, 3.7, and 4, each tied to numbers the notebook actually printed.
- Keep genre **names** out of `X`. Use `"Kids' TV"` only for the percentage in Task 2.

Suggested section order inside the notebook:

1. Setup (`SEED`, imports, `by_size`, `level`).
2. Task 1 — filter, features, unscaled 4-means, `StandardScaler`, `results_1`, Answers 1.7 and 1.8.
3. Task 2 — elbow k = 1…8, chosen k, profiles, Kids' TV shares, `results_2`, Answers 2.2, 2.6, 2.8.
4. Task 3 — 40-row sample, Ward linkage, dendrogram, `fcluster`, full-data `AgglomerativeClustering`, cross table, `results_3`, Answers 3.2, 3.6, 3.7.
5. Task 4 — four-feature K-Means, `results_4`, Answer 4.
