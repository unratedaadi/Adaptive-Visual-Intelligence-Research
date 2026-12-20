# Data staging

Place user-acquired input under `raw/` and processed, co-registered tiles under `processed/`. These paths are git-ignored. Record each scene and label source in `metadata.csv`; include `tile_id,region,date,season,imagery_path,mask_path,label_tier,label_source,cloud_fraction`. Do not commit restricted or licensed data. Labels: 0 healthy, 1 stress, 2 severe degradation, 255 ignored.

No imagery or ground truth is bundled. Proxy masks based on NDVI/NDMI/climate anomalies are not independent truth and must be reported as proxy evaluation.

