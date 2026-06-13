# JWST image dataset

`manifest.csv` is the single source of truth for this dataset. Each row is one
James Webb Space Telescope photo from NASA's Flickr account:

| column            | meaning                                                        |
|-------------------|----------------------------------------------------------------|
| `photo_id`        | Flickr photo ID                                                |
| `canonical_label` | Object-type label (nebula, galaxy, etc.)                       |
| `url`             | Public Flickr CDN URL of the largest available size            |
| `is_test`         | `true` for the held-out test set (stratified, seed 42)         |

## Where the labels came from

Labels were derived in the upstream [JWST-langfuse] pipeline by consolidating
the photos' Flickr tags through an ordered rule list
(`include/tag_consolidation.py`), then exported with
`scripts/export_manifest.py`. Only photos with a canonical label are included;
photos whose Flickr size lookup failed at export time were excluded so the
manifest is fully self-contained.

The train/test split is stratified by label (test set spread proportionally
across labels) with a fixed random seed (42), so it is reproducible and must
not be re-rolled.

## Reproducing the dataset

```bash
python scripts/download_images.py
```

downloads every image to `data/images/{photo_id}.jpg` (gitignored). No API
key needed — the URLs are public CDN links. The script skips existing files,
retries failures, and verifies that the files on disk match the manifest.

If you already have the images locally:

```bash
python scripts/download_images.py --local-source /path/to/images
```

copies matching files instead of downloading them.
