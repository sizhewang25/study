# Analysis v5 paper command manuals

## Step 0: Prepare a group config in config/groups/

e.g., group id: pro-paper 

## Step 1: Get bounds of pooled datasets

Purpose: distance and RTT normlization

python -m scripts.analysis.v5.cli report-bounds --group pro-paper  

outputs/analysis/v5/_cross/bounds/pro-paper.seen/bounds.json

```
  "computed": {
    "dist_norm_km_max": -,
    "rtt_norm_ms_max": -
  },
```

Then copy back to pro-paper configs:

```
analysis:
  common:
    dist_norm_km:
      min: 0.0
      max: -
    rtt_norm_ms:
      min: 0.0
      max: -
```

## Step 2: Prerequisites per dataset

```
for r in pro-as0{1,2,3}-{mesh,loso}; do
  python -m scripts.analysis.v5.cli build-answer-space --run-id $r   # sites, seeds, pixels → answer-space/healpix-128/{meta.json,sites.csv,…}
  python -m scripts.analysis.v5.cli classify --run-id $r             # per-TG labels → classify/healpix-128/<method>_tgs.parquet (holds each TG's fold)
done
```

We get per-target classification.


## Step 3: Get dataset stats

python -m scripts.analysis.v5.cli report-dataset --group pro-paper

outputs/analysis/v5/_cross/dataset/pro-paper/dataset.csv
outputs/analysis/v5/_cross/dataset/pro-paper/dataset.manifest.json

## Step 4: Error Distance

### S4.1 - Error-distance CDF and percentile table

```
python -m scripts.analysis.v5.cli plot-error-cdf --group pro-paper
```

Figure: Pooled error_cdf.pooled.norm.cut.png

Table: json of error_cdf.pooled.norm.cut.png

Read values:

```
import pandas as pd
df = pd.read_csv()
df.filter(regex=r"^(method_label|n_solved|n_failed|pred_dist.*)$")
```

### S4.2 What Limits Shortest Ping 

VP-distance CDF

```
python -m scripts.analysis.v5.cli plot-vp-distance-cdf --group pro-paper
```

wrote /home/nuwinslab/workspace/atnt/cbg-framework/outputs/analysis/v5/_cross/vp-distance-cdf/pro-paper.seen/vp_distance_cdf.norm.png

Check median d_geo and d_sp, and gap zero_share_pct
```
df = pd.read_csv('vp_distance_cdf.norm.csv')
df.filter(regex=r"^(series|p50_norm.*|zero_share_pct)$")
```

```
df = pd.read_csv('vp_distance_cdf.norm.shares.csv')
df.filter(regex=r"^(series|p50_norm.*|zero_share_pct)$")
```

### Δ_VP vs distance-to-interconnect scatter and clusters

pni_gap.manifest.json
- overall and per-cluster rho_tgs

### Min-RTT boxes per cluster

pni_cluster_rtt.csv	

```
df.filter(regex=r"^(cluster|tgs_pct|n_sites|.*_norm)$")
```







