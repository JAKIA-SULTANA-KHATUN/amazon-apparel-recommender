# Amazon Apparel Recommender

A content-based recommender over Amazon women's tops. Given one product, it
returns the most similar items by comparing their titles — no ratings, no
user history, just the text.

Built while working through the Coding Club India machine learning course,
on the course's Amazon apparel dataset.

## Approach

**Cleaning.** The raw feed of ~180K listings is reduced to the fields that
matter (`asin`, `brand`, `color`, `product_type_name`, `title`,
`medium_image_url`, `formatted_price`), then filtered down in stages:
rows missing a price or colour are dropped, and near-duplicate titles —
the same garment relisted with one word changed — are collapsed. That
leaves roughly 16K distinct products.

**Text processing.** Titles are lowercased, stripped of punctuation and
stopwords, and tokenised. Stemming was tried and rejected: it mangles brand
and fabric words badly enough to hurt the matches, which the notebook shows
rather than asserts.

**Two similarity models.**

| Model | Vectoriser | Distance |
|---|---|---|
| Bag of Words | `CountVectorizer` over titles | Euclidean over the sparse matrix |
| TF-IDF | `TfidfVectorizer` over titles | Euclidean, weighted by term rarity |

TF-IDF is the better of the two here: common filler words like *women*,
*top* and *sleeve* appear in nearly every title, so BoW spends most of its
distance budget on words that carry no signal.

**Reading the results.** `plot_heatmap_image` renders each recommendation
with its product photo beside a heatmap of which title words matched and
how strongly, so a bad recommendation can be traced to the word that caused
it instead of being taken on trust.

## Running it

```bash
pip install numpy pandas matplotlib seaborn scikit-learn nltk pillow requests beautifulsoup4
jupyter notebook apparel_recommender.ipynb
```

The notebook expects `tops_fashion.json` in the working directory and writes
intermediate frames to `pickles/`. **Neither is in this repo** — the dataset
belongs to the course, so it is not redistributed here. The first cells
rebuild the pickles from the JSON once you have it.

Outputs are committed, so the recommendations and heatmaps are readable
without running anything. Product thumbnails are fetched live from Amazon
image URLs in the dataset.

## Scope

Content-based only. There is no collaborative filtering and no model of the
user — two products are similar if their titles are similar. Extending it
with the Word2Vec title embeddings would be the natural next step.
