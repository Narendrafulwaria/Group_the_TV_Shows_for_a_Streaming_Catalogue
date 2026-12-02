# Group the TV Shows for a Streaming Catalogue

Unsupervised grouping of about 2,400 TV shows from a public streaming-catalogue snapshot. Groups are built only from numbers about each title: season count, release year, an age-rating score, the number of genre tags, and the number of countries. Genre names are not used as features.

The catalogue lists what was available, not what anyone watched. These groups are a way to organise that list. They are not a claim about how any streaming service labels its shows, and they are not a genre taxonomy.

## Questions

1. Do the TV shows fall into a few groups when only numeric features are used?
2. How many groups make sense, and what does each group look like?
3. Do K-Means and hierarchical clustering agree, and what can a catalogue team trust?

## Results

The notebook keeps **2,410** TV shows and drops **2** with no age rating, leaving **2,408**. Features are standardised before clustering. K-Means inertia from 1 to 8 groups keeps falling (`12040, 9427, 7980, 6553, 5586, 4679, 4260, 3936`), so there is no sharp elbow. **k = 4** is used for every later step.

| Group | Shows | What the numbers say |
|---|---:|---|
| 0 | 1,586 | Recent short adult series: about 1.4 seasons, year 2017, maturity 2.5, Kids' TV share 0.9% |
| 1 | 596 | Kids and family: maturity 0.5, Kids' TV share 58.9% |
| 2 | 160 | Long-running series: about 6.3 seasons, year 2010 |
| 3 | 66 | Multi-country co-productions: about 3.5 countries, Kids' TV share 51.5% |

Ward hierarchical clustering on the same scaled data cuts the catalogue differently (`1167, 1009, 167, 65`). The two methods agree on the multi-country pile (65 of 66 shows). The largest K-Means group splits across two Ward groups (1,119 and 454). Dropping `n_countries` and refitting barely moves the K-Means sizes (`1594, 593, 162, 59`).

## How to run

The catalogue file must sit next to the notebook and be named `netflix_titles.csv`.

```bash
pip install pandas numpy scikit-learn scipy matplotlib jupyter
jupyter notebook tv_show_groups.ipynb
```

Run all cells from the top. In Google Colab, upload `netflix_titles.csv` into the same folder the notebook reads, then run all cells.

Pinned settings inside the notebook: `random_state=42` and `n_init=10` on every K-Means fit. Hierarchical clustering uses Ward linkage. After every reported fit, group 0 is the largest group.

## Data

`netflix_titles.csv` has 7,787 titles (`Movie` and `TV Show`). This project uses TV shows only.

| Column | Use |
|---|---|
| `type` | Keep `TV Show` |
| `duration` | Number of seasons |
| `release_year` | Feature |
| `rating` | Mapped to a maturity score from 0 (kids) to 3 (adult). Missing ratings are dropped |
| `listed_in` | Count of tags only. The `"Kids' TV"` share is computed after clustering, for naming |
| `country` | Count of countries. A blank country counts as 1 |

`show_id`, `director`, `cast`, `date_added`, and `description` are not features.

## Notebook layout

1. **Prepare the shows.** Filter, build the five features, show that unscaled K-Means is dominated by release year, then scale.
2. **K-Means.** Elbow for k = 1…8, fit k = 4, profile each group, and record the Kids' TV share.
3. **Hierarchical clustering.** Ward dendrogram on a 40-show sample (top join height 9.38), Ward groups on all 2,408 shows, and a cross table against K-Means.
4. **Recommendation.** Refit K-Means without `n_countries` and state one catalogue use, plus what the groups cannot support.

## Project files

| File | Role |
|---|---|
| `tv_show_groups.ipynb` | Completed analysis, with outputs |
| `netflix_titles.csv` | Catalogue |
| `problemstatement.md` | Assignment brief and reference numbers |
| `implementation.md` | Cell-by-cell build notes |
| `architecture.md` | Data flow for the notebook |
