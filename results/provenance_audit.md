# Provenance & License Audit — Day16-DriveSearch (Phase 4.1)

- **Manifest SHA-256:** `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`

## 1. BDD100K Subset (`100` images: `20` dev / `80` cand)
- **License:** UC Berkeley / BDD100K License (`https://doc.bdd100k.com/license.html`) — free for educational, research, and non-profit use; commercial use requires BDD/BAIR Commons membership or UC Berkeley OTL.
- **Local `LICENSE.md` present:** `True`

### Mirror Reachability Checks
- `official_portal` (`https://bdd-data.berkeley.edu/`): reachable=`False`, status=`None`
- `official_license` (`https://doc.bdd100k.com/license.html`): reachable=`False`, status=`None`
- `official_homepage` (`https://www.bdd100k.com/`): reachable=`False`, status=`None`
- `legacy_dl_server` (`http://dl.yf.io/bdd100k/`): reachable=`True`, status=`200`

### Missing / Incomplete Provenance Recorded Honestly
- Upstream archive origin: BDD100K_Day16_100_images.zip was provided locally as a pre-sampled 100-image subset; the upstream zip checksum from bdd-data.berkeley.edu was not independently verified against the full 100K archive.
- Note in SOURCE_README.md: mentions 'BDD100K: Images 10K' on line 3 alongside 'Images 100K' in title; manifest source_archive_path uses train/img/*.jpg and val/img/*.jpg.
- Original BDD100K per-image video timestamp/attribute metadata (weather/scene/timeofday JSON from det_20/labels) is not included in the 100-image ZIP.
- Commercial restriction: BDD100K License permits educational, research, and non-profit use freely, while commercial use is restricted to BDD/BAIR Commons members or UC Berkeley OTL agreements.

## 2. Wikimedia Commons Subset (`100` images: `20` dev / `80` cand)
- **Cryptographic SHA-1 API verified:** `100 / 100`
- **Commercial-use permitted licenses:** `100 / 100`
- **ShareAlike (`BY-SA`) count:** `56`
- **Per-image license metadata issues:** `0`
- **License breakdown:** `{'CC BY-SA 3.0': 16, 'CC0': 17, 'CC BY-SA 4.0': 30, 'CC BY 2.0': 12, 'CC BY 3.0': 6, 'CC BY-SA 2.0': 8, 'CC BY 4.0': 6, 'Public domain': 2, 'CC BY 3.0 de': 1, 'CC BY-SA 3.0 it': 1, 'CC BY-SA 2.5': 1}`
