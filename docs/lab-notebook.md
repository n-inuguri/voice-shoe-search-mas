# Lab notebook

Dated findings, newest first. Include numbers and the config that produced them (model, seed, parameters, commit). This is the raw material for the blog posts and the technical report. Record negative results too.

Entry template:

```
## YYYY-MM-DD: short title
- Question:
- Setup (models, data, seed, commit):
- Result (numbers):
- What it means / next step:
```

## 2026-11-17: catalogue ingested, and what UT Zappos50K actually contains
- Question: what is in the dataset, and does it support the M1 go/no-go (D15)?
- Setup: `ut-zap50k-images-square.zip` (sha256 `fc86768f4053…`, 137.6 MB) and
  `ut-zap50k-data/meta-data.csv`; ingest via `python -m shoesearch.catalogue.ingest`;
  seed 17. Numbers from the commit that adds this entry.
- Result:
  - **50,066 images, 50,025 metadata rows.** 6 images have no metadata row (kept, flagged
    `has_metadata = 0`); 35 CIDs appear in more than one image file, so the catalogue unit
    is the image, not the product. Ingest takes 2.9 s and the database is 43.7 MB.
  - **Images are 136x136 RGB.** CLIP ViT-B-16 wants 224x224, so every image is upscaled
    about 1.65x. Recorded as a threat to validity for H1 (R4): part of any gap between the
    fashion and generic checkpoints could be upscaling behaviour rather than fashion tuning.
  - **Brand exists only in the directory path**, not in the CSV: 686 brands, 4 categories,
    21 category/sub-category pairs. The CSV keys on `CID` as `product-colour` while files
    are named `product.colour.jpg`; the two need reconciling before they join at all.
  - Attribute fill rates: Category, SubCategory, Gender 100%; Closure 97.2%; Material 94.5%;
    Insole 80.1%; ToeStyle 73.7%; **HeelHeight only 59.9%**.
  - Attributes are multi-valued and semicolon-separated. Raw `Material` has 941 distinct
    strings; exploded into facets it has **63**. "Leather" matches 15,250 items by exact
    string but **23,329** once exploded. Stored both ways: raw for display, exploded in
    `item_facets` for filtering.
- What it means / next step: the templated query set for D15 should be built from the
  fully-populated fields (Category, SubCategory, Gender, Brand) plus exploded facets, and
  must not require HeelHeight, which is missing for 40% of the catalogue. The 136px source
  resolution goes in the threats-to-validity list for any H1 claim. Next: encode speed
  benchmark for both checkpoints, then the full 50k embed.

## 2026-11-17: project started
- Architecture draft v0.1 written (docs/architecture/architecture.md). No experiments yet.
