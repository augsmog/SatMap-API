# Autumn8me Geospatial ML Platform — Product Requirements Document

**Version:** 1.0
**Date:** March 19, 2026
**Author:** Product Strategy Team
**Status:** Draft for Executive Review

---

## Executive Summary

Autumn8me has built FairwayIQ, a golf caddy app that maps all 30,000 US golf courses using free satellite and aerial imagery (NAIP at 30–60 cm, USGS 3DEP LiDAR) combined with ML segmentation (Meta's SAM 2). The entire pipeline costs under $2,000 to process every US course — a breakthrough in cost-efficient geospatial intelligence.

This PRD defines the expansion of that core technology into 10 industry verticals. The fundamental thesis: any problem that requires segmenting, classifying, or measuring objects from overhead imagery can leverage the same pipeline architecture, pre-trained model weights, and data ingestion infrastructure that powers FairwayIQ. Each vertical section below details the product definition, technical approach with specific open-source tools and datasets, risk assessment, business model, and priority score.

### Core Technology Transfer

The golf pipeline provides three reusable components:

1. **Data Ingestion Layer** — Automated retrieval and tiling of NAIP (30–60 cm), Sentinel-2 (10 m), USGS 3DEP LiDAR, and OpenStreetMap vectors. Already handles projection alignment, cloud masking, and mosaic stitching.
2. **Segmentation Engine** — SAM 2 fine-tuned on geospatial imagery with prompt engineering for class-specific extraction. Transfer learning from golf features (turf, sand, water, tree canopy, structures) maps directly to vegetation, impervious surfaces, water bodies, and buildings in other domains.
3. **GeoJSON Output Pipeline** — Standardized vector output with area calculations, elevation integration, and spatial indexing. Each vertical extends this schema with domain-specific attributes.

---

## Vertical 1: Agriculture / Precision Farming

### Product Definition

**Problem Statement:** Farmers managing 500+ acre operations lack affordable, frequently updated maps of field boundaries, crop health, and vegetation stress. Existing precision ag platforms (Climate FieldView, Trimble) charge $3–8/acre/year and lock data in proprietary silos.

**Target Customers:** Mid-to-large-scale row crop farmers, agricultural cooperatives, crop insurance adjusters, USDA Farm Service Agency offices.

**Core API Features:**

- Field boundary detection and parcel delineation from satellite imagery
- Multi-temporal NDVI/crop health time-series analysis
- Crop type classification at the field level
- Yield anomaly detection and stress mapping

**User Stories:**

1. As a **farm manager**, I want automated field boundary maps updated each season so I can track planted acreage without manual GPS surveys.
2. As a **crop insurance adjuster**, I want weekly NDVI change maps so I can verify damage claims against satellite evidence.
3. As an **agricultural cooperative**, I want crop type classification across all member fields so I can forecast aggregate harvest volumes.

**Success Metrics:** Field boundary IoU > 0.85, crop classification accuracy > 90%, NDVI anomaly detection within 5 days of stress onset, cost per field < $0.50/season.

### Technical Approach

**Input Data Sources:**

- **NAIP** (30–60 cm, 4-band RGBIR) — Already in pipeline. Updated every 2–3 years per state.
- **Sentinel-2** (10 m, 13 bands) — Free via Copernicus. 5-day revisit. Provides the temporal frequency NAIP lacks.
- **USDA Cropland Data Layer (CDL)** — 30 m annual raster classification of crop types, 50+ years historical. Free public domain via CropScape (nassgeodata.gmu.edu/CropScape/).
- **USGS 3DEP LiDAR** — Terrain modeling for drainage analysis. Already integrated.

**ML Model Approach & Transfer:**

The golf pipeline's SAM 2 segmentation transfers directly. Golf fairway/rough boundaries are structurally identical to crop field boundaries — both are vegetation polygons with distinct spectral signatures against surrounding land. Fine-tune the existing model on agricultural labels using ~2,000 annotated field boundary samples.

For crop classification, add a temporal dimension: stack 10–20 Sentinel-2 scenes across a growing season and train a lightweight Conv-LSTM or Temporal Attention network on top of SAM 2 embeddings.

**Free Existing Technology:**

- **Fields of The World (FTW)** — 70,462 labeled samples with Sentinel-2 imagery across 24 countries for field boundary segmentation. Paper: arxiv.org/abs/2409.16252.
- **AI4Boundaries** — 7,831 samples at dual resolution (10 m Sentinel-2 + 1 m orthophoto) covering 2.5M+ parcels across 7 European countries. GitHub: github.com/waldnerf/ai4boundaries.
- **CropNet Dataset** — HuggingFace dataset for US crop yield prediction with Sentinel-2 and USDA data across 2,200+ counties (2017–2022). HuggingFace: huggingface.co/datasets/CropNet/CropNet.
- **SatlasPretrain** (Allen Institute) — Foundation model pre-trained on 302M labels from OSM. Swin Transformer backbone. GitHub: github.com/allenai/satlaspretrain_models.
- **IBM-NASA Prithvi-EO-2.0** — 600M parameter geospatial foundation model trained on NASA's Harmonized Landsat-Sentinel data. HuggingFace: huggingface.co/ibm-nasa-geospatial.
- **TorchGeo** — PyTorch domain library for geospatial ML with pre-trained models and dataset loaders. GitHub: github.com/microsoft/torchgeo.

**Training Data Strategy:** Start with FTW (70K samples) for field boundaries. Fine-tune on USDA CDL labels for US-specific crop classification. Requires ~500 hours of annotation for US-specific edge cases. Total labeled data needed: 5,000–10,000 field polygons for boundaries, 50,000+ pixel-level labels for crop type.

**Output Format:** GeoJSON field boundary polygons with attributes: crop_type, ndvi_mean, ndvi_trend, stress_score, area_acres. Raster NDVI time-series as Cloud-Optimized GeoTIFFs.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Low | Direct transfer from golf vegetation segmentation |
| Data | Low | NAIP + Sentinel-2 + CDL all free and comprehensive |
| Market | Medium | Crowded space — must differentiate on price |
| Competitive | High | Climate FieldView, Trimble, Planet have large incumbents |
| Regulatory | Low | No sensitive data involved |
| Accuracy/Liability | Medium | Crop insurance claims require defensible accuracy |

### Business Model

**Pricing:** $0.25–0.75/acre/season for field boundary + crop health. Volume discounts for cooperatives (100K+ acres). API tier at $500/month for 10,000 API calls.

**Revenue Potential:** 900M acres of US cropland. At 5% penetration and $0.50/acre average: $22.5M ARR. Global expansion doubles TAM.

**Time to Market:** 2–3 months from golf base. Field boundary detection is the most direct transfer of the existing pipeline.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 9 |
| Time to Market | 9 |
| Revenue Potential | 7 |
| Risk Level (10 = lowest) | 6 |
| **Composite** | **7.75** |

---

## Vertical 2: Insurance Property Risk Assessment

### Product Definition

**Problem Statement:** Property insurers spend $2–5B annually on manual property inspections and rely on outdated imagery to assess roof condition, vegetation encroachment, and flood exposure. Claims processing takes 15–30 days when it could take hours with automated aerial analysis.

**Target Customers:** P&C insurance carriers, reinsurers, insurtech platforms, claims adjustment firms.

**Core API Features:**

- Building footprint extraction with roof type classification (flat, gable, hip, complex)
- Roof condition scoring (age estimation, damage indicators, material type)
- Vegetation proximity / wildfire risk scoring
- Flood zone overlay with elevation-based risk modeling

**User Stories:**

1. As an **underwriter**, I want automated roof type and condition scores for every property in a quote so I can price policies without ordering manual inspections.
2. As a **claims adjuster**, I want pre/post-event imagery comparison so I can verify storm damage claims within 24 hours.
3. As a **portfolio risk manager**, I want aggregate wildfire and flood exposure scores across my book of business so I can manage catastrophe reserves.

**Success Metrics:** Building detection F1 > 0.92, roof type classification accuracy > 85%, roof condition scoring within 1 grade of expert assessment, processing < 2 seconds per property.

### Technical Approach

**Input Data Sources:**

- **NAIP** (30–60 cm) — Primary source for roof detail. Sufficient resolution for material and condition classification.
- **USGS 3DEP LiDAR** — Roof pitch estimation, building height, tree canopy proximity measurement.
- **Sentinel-1 SAR** — Cloud-penetrating flood extent mapping. Free via Copernicus.
- **FEMA NFHL** — National Flood Hazard Layer for zone classification.
- **OSM** — Building footprint seeds for pre-training.

**ML Model Approach & Transfer:**

Golf clubhouse and maintenance building detection from the golf pipeline transfers directly to general building footprint extraction. The tree canopy segmentation model transfers to vegetation encroachment scoring. Add a ResNet-50 classification head on top of SAM 2 crops for roof type and material classification.

**Free Existing Technology:**

- **Microsoft Global ML Building Footprints** — 1.4B building footprints globally, 129.6M in the US alone. GeoJSON format. GitHub: github.com/microsoft/GlobalMLBuildingFootprints. License: ODbL.
- **Inria Aerial Image Labeling Dataset** — Building footprints at 0.3 m across 5 cities for benchmarking.
- **Roboflow Aerial Roof Classification** — Pre-trained model with 929 labeled roof images for flat/gable/hip classification. universe.roboflow.com/aerialroofimages/aerial-roof-classification.
- **satellite-image-deep-learning/techniques** — Master reference repo covering building extraction, roof classification, flood mapping. GitHub: github.com/satellite-image-deep-learning/techniques.
- **ESA SNAP Toolbox** — Free Sentinel-1 SAR processing for flood extent mapping.

**Training Data Strategy:** Bootstrap with Microsoft's 129.6M US building footprints. Fine-tune roof classification on 10,000–20,000 manually labeled roof patches (sourced from NAIP). Flood models can leverage existing Sentinel-1 flood mapping literature with ~5,000 labeled flood extent samples.

**Output Format:** GeoJSON building polygons with attributes: roof_type, roof_material, roof_condition_score (1–10), building_height_ft, tree_proximity_ft, flood_zone, wildfire_risk_score. JSON risk summary per property.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Medium | Roof condition scoring is harder than detection |
| Data | Low | NAIP + Microsoft footprints + FEMA data all free |
| Market | Low | Insurance industry actively seeking automation |
| Competitive | Medium | Cape Analytics, Nearmap have head starts |
| Regulatory | Medium | State insurance regulations vary |
| Accuracy/Liability | High | Incorrect risk scores can cause financial harm |

### Business Model

**Pricing:** $1–3/property for single assessment, $0.50/property/year for monitoring. Enterprise API: $10K–50K/month based on volume.

**Revenue Potential:** 140M US residential properties. At 2% penetration and $1.50/property: $4.2M ARR. Insurance industry willingness to pay is high. Enterprise contracts can reach $500K–2M/year.

**Time to Market:** 3–4 months. Building detection is close to golf structures, but roof classification needs dedicated training data.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 8 |
| Time to Market | 7 |
| Revenue Potential | 9 |
| Risk Level (10 = lowest) | 6 |
| **Composite** | **7.50** |

---

## Vertical 3: Pool & Structure Detection for Tax Assessment

### Product Definition

**Problem Statement:** County tax assessors rely on decade-old property records and infrequent manual inspections to identify unpermitted pools, additions, and accessory structures. Studies show 10–20% of swimming pools are unreported, costing municipalities millions in lost property tax revenue.

**Target Customers:** County assessor offices, municipal governments, property tax consulting firms.

**Core API Features:**

- Swimming pool detection and measurement (area, shape classification)
- Accessory structure detection (sheds, detached garages, patios, decks)
- Permitted vs. as-built comparison analysis
- Change detection between assessment years

**User Stories:**

1. As a **county assessor**, I want a map of every pool and accessory structure in my jurisdiction so I can identify unreported improvements and recover lost tax revenue.
2. As a **property tax consultant**, I want automated change detection between assessment periods so I can flag new construction for reassessment.
3. As a **municipal planner**, I want impervious surface measurements for every parcel so I can calculate stormwater management fees accurately.

**Success Metrics:** Pool detection precision > 0.90, recall > 0.85, structure detection IoU > 0.80, false positive rate < 5% per parcel.

### Technical Approach

**Input Data Sources:**

- **NAIP** (30–60 cm) — Primary. Pool detection requires at minimum 0.5 m resolution; NAIP meets this threshold.
- **USGS 3DEP LiDAR** — Distinguishes above-ground structures from ground-level features (patios vs. decks).
- **County parcel boundaries** — Free from most county GIS departments and state geoportals.
- **OSM** — Building footprint priors.

**ML Model Approach & Transfer:**

Golf course water hazard detection (ponds, lakes) transfers directly to pool detection — both are small water bodies with distinct spectral signatures in NAIP's near-infrared band. The golf bunker detection model (small bright polygons) provides a starting architecture for deck and patio detection. Fine-tune SAM 2 with pool-specific prompts.

**Free Existing Technology:**

- **GitHub: akhilchibber/Swimming-Pool-Detection** — Deep learning pool detection in satellite imagery with complete training pipeline.
- **GitHub: yacine-benbaccar/Pool-Detection** — Pool detection in satellite images with documented methodology.
- **Kaggle Aerial Imagery Semantic Segmentation** — Multiple datasets with pool and structure labels at kaggle.com/datasets/humansintheloop/semantic-segmentation-of-aerial-imagery.
- **ArcGIS Pool Detection Tutorial** — AutoML implementation achieving 80% precision, 85% recall at 0.3–0.5 m/pixel.
- **Dstl Satellite Imagery Feature Detection** — Kaggle competition dataset with structure labels at 0.3 m resolution.

**Training Data Strategy:** Pool detection is well-constrained. Start with 2,000–5,000 labeled pool examples from NAIP (blue/turquoise spectral signature makes semi-automated labeling feasible). Accessory structures require 5,000–10,000 labeled examples. Total annotation: ~200 hours.

**Output Format:** GeoJSON per parcel: pool polygons (area_sqft, shape_type), structure polygons (type, area_sqft, estimated_height), impervious_surface_pct. CSV summary for tax roll integration.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Low | Pool detection is a well-solved problem |
| Data | Low | NAIP is ideal resolution and free |
| Market | Low | Direct ROI — every detected pool = recovered tax revenue |
| Competitive | Low | EagleView has market share but is expensive |
| Regulatory | Low | Government use case with clear legal authority |
| Accuracy/Liability | Medium | False positives waste inspector time |

### Business Model

**Pricing:** $0.10–0.25/parcel for initial scan, $5,000–25,000/county for full jurisdiction analysis. Annual update subscription at 50% of initial cost.

**Revenue Potential:** 3,143 US counties, average 50,000 parcels each. At 10% county penetration and $15K/county: $4.7M ARR. Municipalities consistently report 10–20x ROI.

**Time to Market:** 1–2 months. Most direct transfer from golf water hazard detection.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 9 |
| Time to Market | 10 |
| Revenue Potential | 6 |
| Risk Level (10 = lowest) | 9 |
| **Composite** | **8.50** |

---

## Vertical 4: Carbon Credit & Environmental Verification

### Product Definition

**Problem Statement:** The $2B voluntary carbon credit market suffers from a verification crisis. Over 90% of rainforest carbon offsets have been questioned for additionality. Buyers need independent, satellite-based Measurement, Reporting, and Verification (MRV) to trust offset claims.

**Target Customers:** Carbon credit registries (Verra, Gold Standard), corporate sustainability teams, offset project developers, ESG fund managers.

**Core API Features:**

- Tree canopy cover mapping and change detection
- Above-ground biomass density estimation
- Deforestation and degradation alerting
- Carbon stock quantification per parcel with uncertainty bounds

**User Stories:**

1. As a **carbon registry auditor**, I want satellite-verified canopy cover timelines so I can validate that an offset project's forest actually exists and is growing.
2. As a **corporate sustainability officer**, I want independent biomass estimates for the offsets I've purchased so I can report credible Scope 3 neutralization.
3. As an **offset project developer**, I want quarterly monitoring reports with change detection so I can demonstrate additionality to buyers.

**Success Metrics:** Canopy cover change detection accuracy > 90%, biomass estimation within 20% of ground-truth, deforestation alerts within 10 days of event, coverage of all major offset registries.

### Technical Approach

**Input Data Sources:**

- **Sentinel-2** (10 m, 5-day revisit) — Primary for canopy cover monitoring. NDVI and vegetation indices.
- **USGS 3DEP LiDAR** — Canopy height models for US forests. Direct biomass correlation.
- **NASA GEDI** — Global forest structure and biomass measurements. 25 m footprints. Free via NASA LP DAAC.
- **Landsat Archive** — 50+ year baseline for historical forest cover. Free public domain.

**ML Model Approach & Transfer:**

Golf course tree canopy segmentation (distinguishing tree lines from fairways) transfers to general forest canopy mapping. The LiDAR-derived canopy height models from the golf pipeline (used for flyover visualizations) transfer directly to biomass estimation. Add a temporal stack for change detection using Sentinel-2 monthly composites.

**Free Existing Technology:**

- **DeepForest** — First open-source deep learning model for tree crown detection and segmentation. Pre-trained model included. GitHub: github.com/weecology/DeepForest.
- **Open-Canopy Dataset** — 87,000+ km² of 1.5 m resolution canopy heights combining SPOT 6-7 imagery with aerial LiDAR. HuggingFace: huggingface.co/datasets/AI4Forest/Open-Canopy.
- **OpenForest Data Catalog** — 86 open-access forest monitoring datasets. GitHub: github.com/RolnickLab/OpenForest.
- **NASA GEDI L4A/L4B Products** — Point-level and gridded above-ground biomass density estimates. Free via ORNL DAAC.
- **Open Foris** — Community-driven forest monitoring tools. openforis.org.
- **Google Earth Engine** — Petabyte-scale forest monitoring datasets including Global Forest Change (Hansen et al.).

**Training Data Strategy:** DeepForest provides pre-trained weights for tree crown segmentation. Fine-tune on 5,000 annotated canopy samples from NAIP. Biomass models calibrate against GEDI ground-truth points (~10,000 calibration samples available). Total new labeling: ~300 hours for US-specific forest types.

**Output Format:** GeoJSON canopy polygons with attributes: canopy_cover_pct, canopy_height_m, estimated_agb_tons_ha, carbon_stock_tons, change_since_baseline. Time-series rasters as Cloud-Optimized GeoTIFFs. JSON verification reports per offset project.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Medium | Biomass estimation has inherent uncertainty |
| Data | Low | GEDI + Sentinel-2 + Landsat provide comprehensive coverage |
| Market | Medium | Market growing fast but volatile (policy-dependent) |
| Competitive | Medium | Pachama, Chloris Geospatial, NCX are funded competitors |
| Regulatory | High | Carbon credit standards still evolving; EU CBAM, Article 6 |
| Accuracy/Liability | High | Over-credited offsets are a reputational and legal risk |

### Business Model

**Pricing:** $0.02–0.05/acre/year for monitoring. $5,000–20,000/project for baseline assessment. Enterprise platform: $50K–200K/year for registries.

**Revenue Potential:** 1.6B forested acres in the US. Voluntary carbon market projected at $50B by 2030. At modest penetration: $10–30M ARR potential. High-value enterprise contracts with registries.

**Time to Market:** 4–6 months. Tree canopy transfers from golf, but biomass calibration and verification reporting require dedicated development.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 7 |
| Time to Market | 6 |
| Revenue Potential | 8 |
| Risk Level (10 = lowest) | 5 |
| **Composite** | **6.50** |

---

## Vertical 5: Solar Rooftop Assessment

### Product Definition

**Problem Statement:** Solar installers spend $500–2,000 per qualified lead on manual site assessments. The industry needs automated roof segmentation, shade analysis, and panel layout optimization from aerial imagery to pre-qualify homes at scale.

**Target Customers:** Solar installation companies, solar lead generation platforms, electric utilities with rooftop programs, municipal solar mapping initiatives.

**Core API Features:**

- Roof segmentation with slope and azimuth estimation
- Shade analysis using canopy + building obstruction modeling
- Optimal panel layout with estimated kWh generation
- Existing solar panel detection (market penetration mapping)

**User Stories:**

1. As a **solar installer**, I want pre-qualified leads with roof measurements and shade analysis so I can reduce site visit costs by 60%.
2. As a **utility program manager**, I want rooftop solar potential mapped across my service territory so I can target incentive programs to high-potential areas.
3. As a **solar marketplace**, I want instant panel layout renders so homeowners can visualize their installation before requesting a quote.

**Success Metrics:** Roof segmentation IoU > 0.90, slope estimation within 5°, annual kWh estimate within 10% of PVWatts, existing panel detection F1 > 0.88.

### Technical Approach

**Input Data Sources:**

- **NAIP** (30–60 cm) — Roof outline detection. Already in pipeline.
- **USGS 3DEP LiDAR** — Critical for roof pitch, azimuth, and shade modeling. Sub-meter elevation accuracy.
- **NREL Solar Resource Data** — TMY (Typical Meteorological Year) irradiance data. Free API.
- **OSM** — Building footprint priors.

**ML Model Approach & Transfer:**

Golf green and bunker detection (small, well-defined polygons within larger areas) parallels roof facet segmentation. The LiDAR surface model processing from golf terrain mapping transfers directly to roof pitch and azimuth calculation. Add a solar irradiance calculation layer using NREL data.

**Free Existing Technology:**

- **NREL Panel-Segmentation** — Most comprehensive open-source package for solar panel detection and metadata extraction. VGG16 architecture. GitHub: github.com/NREL/Panel-Segmentation.
- **Deep Learning for Solar Panel Recognition** — YOLOv5-based detection with Unet++, FPN, DeepLab models. GitHub: github.com/saizk/Deep-Learning-for-Solar-Panel-Recognition.
- **Roboflow Solar Panel Detection Models** — Multiple pre-trained models. GeoGov2 semantic segmentation, Roboflow-100 object detection, Brad Dwyer aerial panels (70% mAP).
- **NREL PVWatts Calculator** — Free API for estimating solar energy production based on location, system size, tilt, azimuth. pvwatts.nrel.gov.
- **Nature Scientific Data: Crowdsourced Aerial PV Dataset** — Annotated solar arrays with installation metadata.

**Training Data Strategy:** Building footprints from Microsoft (129.6M US) provide roof extents. NREL Panel-Segmentation provides pre-trained solar detection weights. Fine-tune roof facet segmentation on 5,000–8,000 labeled roofs from NAIP + LiDAR. Shade modeling uses existing tree canopy from the golf pipeline. Total new labeling: ~400 hours.

**Output Format:** GeoJSON roof facet polygons with attributes: slope_deg, azimuth_deg, usable_area_sqft, annual_shade_pct, estimated_kwh_year, optimal_panel_count, existing_panels_detected. JSON quote-ready summary.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Medium | Shade modeling accuracy depends on LiDAR coverage |
| Data | Low | NAIP + 3DEP + NREL all free and high-quality |
| Market | Low | Solar industry growing 20%+ annually |
| Competitive | High | Google Sunroof, Aurora Solar, Nearmap are entrenched |
| Regulatory | Low | Encourages clean energy adoption |
| Accuracy/Liability | Medium | Inaccurate kWh estimates affect installer economics |

### Business Model

**Pricing:** $2–5/property for full assessment. $0.50/property for panel detection only. API tier: $1,000–5,000/month. Installer platform: $10K–50K/year.

**Revenue Potential:** 80M single-family homes suitable for solar. At 3% penetration and $3/property: $7.2M ARR. Solar installers have proven willingness to pay for qualified leads.

**Time to Market:** 3–5 months. Building detection transfers from insurance vertical; solar-specific modeling adds 2 months.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 7 |
| Time to Market | 7 |
| Revenue Potential | 7 |
| Risk Level (10 = lowest) | 6 |
| **Composite** | **6.75** |

---

## Vertical 6: Construction Site Monitoring

### Product Definition

**Problem Statement:** Construction projects waste 30% of materials and overrun schedules by an average of 20 months on large projects. Satellite-based progress monitoring provides objective, timestamped evidence of site activity without deploying cameras or drones.

**Target Customers:** General contractors, construction lenders, surety bond companies, municipal permitting offices.

**Core API Features:**

- Automated change detection between observation dates
- Earthwork volume estimation from elevation differencing
- Structure emergence tracking (foundation, framing, roofing milestones)
- Site activity classification (active, idle, completed)

**User Stories:**

1. As a **construction lender**, I want monthly satellite progress reports so I can verify draw requests against actual site development before releasing funds.
2. As a **general contractor**, I want automated earthwork volume estimates so I can reconcile subcontractor invoices against measured cut/fill.
3. As a **municipal inspector**, I want alerts when permitted sites show no activity for 90+ days so I can investigate stalled projects.

**Success Metrics:** Change detection accuracy > 85%, earthwork volume within 15% of survey, milestone detection recall > 80%, processing within 48 hours of image acquisition.

### Technical Approach

**Input Data Sources:**

- **Sentinel-2** (10 m, 5-day revisit) — Coarse change detection for site activity classification.
- **NAIP** (30–60 cm) — High-resolution baseline and milestone verification.
- **USGS 3DEP LiDAR** — Pre-construction terrain baseline for volume estimation.
- **Planet NICFI** — Free 4.77 m monthly tropical basemaps (for international expansion).

**ML Model Approach & Transfer:**

Golf course construction and renovation monitoring (new greens, bunker reshaping, drainage installation) is structurally identical to general construction site monitoring. The existing change detection between NAIP vintages transfers directly. Sentinel-2 temporal stacking adds the frequent revisit cadence that NAIP lacks.

**Free Existing Technology:**

- **LEVIR-CD Dataset** — 637 pairs of Google Earth images at 0.5 m for building change detection. Standard benchmark.
- **WHU Building Change Detection Dataset** — 0.3 m aerial imagery pairs for change detection training.
- **GitHub: rodekruis/automated-building-detection** — Deep learning building detection outputting GeoJSON vectors from satellite imagery.
- **OpenConstruction Dataset Catalog** — 51 datasets (2015–2024) spanning ground, UAV, and satellite platforms for construction monitoring.
- **Raster Vision** — Open-source ML framework for satellite imagery with chip classification and semantic segmentation. GitHub: github.com/azavea/raster-vision. Apache 2.0 license.

**Training Data Strategy:** LEVIR-CD (637 image pairs) and WHU datasets provide pre-training for change detection. Fine-tune on 3,000–5,000 construction-specific change examples from Sentinel-2 temporal stacks. Earthwork volume estimation requires calibration against ~200 surveyed sites. Total new labeling: ~500 hours.

**Output Format:** GeoJSON change polygons with attributes: change_type (earthwork, structure, paving, landscaping), change_area_sqft, estimated_volume_cuyd (for earthwork), confidence_score. Time-series GIF visualizations. PDF progress reports.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Medium | Volume estimation from satellite has inherent uncertainty |
| Data | Medium | Sentinel-2 at 10 m may miss fine construction details |
| Market | Medium | Construction industry is slow to adopt new technology |
| Competitive | Low | Few satellite-based competitors focused on construction |
| Regulatory | Low | No sensitive data |
| Accuracy/Liability | Medium | Volume and milestone errors affect financial decisions |

### Business Model

**Pricing:** $500–2,000/site/month for monitoring. $50–200/site for single analysis. Enterprise: $20K–100K/year for portfolio monitoring.

**Revenue Potential:** 900,000 active US construction sites. At 1% penetration and $1,000/month average: $108M ARR potential (high-value contracts).

**Time to Market:** 4–6 months. Change detection transfers from golf, but construction-specific milestone classification needs training.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 7 |
| Time to Market | 6 |
| Revenue Potential | 8 |
| Risk Level (10 = lowest) | 6 |
| **Composite** | **6.75** |

---

## Vertical 7: Real Estate Property Intelligence

### Product Definition

**Problem Statement:** Real estate valuations rely on comparable sales and manual appraisals that miss physical property characteristics visible from overhead. Automated extraction of lot features, building footprints, and neighborhood quality indicators from imagery can enrich every valuation, listing, and investment decision.

**Target Customers:** Real estate appraisers, proptech platforms (Zillow, Redfin), commercial real estate investors, mortgage lenders.

**Core API Features:**

- Building footprint extraction with height and floor count estimation
- Lot feature inventory (pool, deck, driveway, landscaping quality)
- Neighborhood quality scoring (vegetation density, roof condition, street condition)
- Property change detection between assessment dates

**User Stories:**

1. As a **real estate appraiser**, I want automated lot feature extraction so I can populate appraisal forms in minutes instead of hours.
2. As a **proptech platform**, I want property intelligence layers enriching every listing so buyers can compare properties on physical characteristics.
3. As a **commercial real estate investor**, I want portfolio-wide building measurements and condition scores so I can identify maintenance capex priorities.

**Success Metrics:** Building footprint IoU > 0.90, height estimation within 1 floor, feature detection F1 > 0.85, processing < 5 seconds per property.

### Technical Approach

**Input Data Sources:**

- **NAIP** (30–60 cm) — Feature detection. Already in pipeline.
- **USGS 3DEP LiDAR** — Building height, floor count estimation. Already integrated.
- **Microsoft US Building Footprints** — 129.6M pre-extracted footprints. Free. github.com/microsoft/USBuildingFootprints.
- **OSM** — Road networks, POI context, building metadata.
- **US Census / ACS** — Demographic and housing characteristic overlays.

**ML Model Approach & Transfer:**

This vertical is a direct aggregation of capabilities from the pool detection (Vertical 3), insurance (Vertical 2), and golf base pipelines. Building footprint + pool + structure detection + vegetation quality scoring compose into a comprehensive property intelligence product with no additional ML development beyond those verticals.

**Free Existing Technology:**

- **Microsoft Global ML Building Footprints** — 1.4B buildings globally with height estimates for recent additions (174M height estimates).
- **Google-Microsoft Open Buildings** — Combined global dataset at source.coop/vida/google-microsoft-open-buildings.
- **BigEarthNet v2.0** — 549,488 Sentinel-1/2 patch pairs for land use classification. 10 European countries. bigearth.net.
- **Prithvi-EO-2.0** — 600M parameter foundation model for land cover and building classification. HuggingFace: huggingface.co/ibm-nasa-geospatial.
- **GitHub: sentinel2-landcover-classification** — Land cover classification using Prithvi and EfficientNet-UNet on Sentinel-2.

**Training Data Strategy:** Leverages all training data from Verticals 2 and 3 (building footprints, pool detection, structure detection). Neighborhood quality scoring requires ~3,000 labeled neighborhood samples. Total incremental labeling: ~150 hours.

**Output Format:** GeoJSON per parcel: building_footprint (area_sqft, height_ft, floors), features[] (pool, deck, garage, shed with areas), lot_metrics (impervious_pct, canopy_pct, landscaping_score), neighborhood_score. JSON property profile.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Low | Aggregation of proven components |
| Data | Low | All inputs free and comprehensive |
| Market | Low | Real estate is the largest asset class |
| Competitive | Medium | Zillow, CoreLogic have proprietary imagery |
| Regulatory | Low | Public property records |
| Accuracy/Liability | Medium | Appraisal accuracy has legal implications |

### Business Model

**Pricing:** $1–3/property for comprehensive profile. $0.25/property for basic footprint. API: $2K–10K/month. Enterprise: $50K–300K/year.

**Revenue Potential:** 140M US residential properties. At 3% penetration and $2/property: $8.4M ARR. High enterprise contract value from proptech platforms.

**Time to Market:** 5–7 months (after Verticals 2 and 3 are complete — depends on building detection + pool detection).

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 9 |
| Time to Market | 6 |
| Revenue Potential | 8 |
| Risk Level (10 = lowest) | 7 |
| **Composite** | **7.50** |

---

## Vertical 8: Autonomous Vehicle HD Map Creation

### Product Definition

**Problem Statement:** HD maps for autonomous driving cost $5,000–30,000/km to create with survey vehicles. Satellite-derived road networks, lane markings, and infrastructure detection can provide a cost-effective base layer that is refined with vehicle sensor data.

**Target Customers:** AV companies, mapping providers (HERE, TomTom), fleet management platforms, municipalities for smart city planning.

**Core API Features:**

- Road network extraction with centerline and edge vectors
- Lane-level segmentation (lane count, width estimation)
- Traffic infrastructure detection (intersections, turn lanes, medians)
- Road surface classification (asphalt, concrete, gravel, dirt)

**User Stories:**

1. As an **AV mapping team**, I want satellite-derived road geometry as a base layer so I can reduce survey vehicle deployment by 50%.
2. As a **municipal planner**, I want lane-level road inventory across my jurisdiction so I can plan restriping and intersection improvements.
3. As a **fleet routing platform**, I want road surface classification so I can route heavy vehicles away from weight-restricted or unpaved roads.

**Success Metrics:** Road extraction F1 > 0.90, lane count accuracy > 85%, centerline positional accuracy < 1 m, coverage of all US paved roads.

### Technical Approach

**Input Data Sources:**

- **NAIP** (30–60 cm) — Lane-level detail visible at this resolution.
- **Sentinel-2** (10 m) — Large-scale road network extraction.
- **OSM** — Road topology, road type classifications, speed limits.
- **USGS 3DEP LiDAR** — Road surface elevation for grade and superelevation.

**ML Model Approach & Transfer:**

Golf cart path detection from the golf pipeline is structurally similar to road extraction — both are narrow linear features segmented from surrounding terrain. The path-following post-processing (connecting segments, removing spurs) transfers directly to road network vectorization.

**Free Existing Technology:**

- **DeepGlobe Road Extraction Dataset** — 8,570 images, 2,220 km² at 50 cm resolution. Standard benchmark for road extraction.
- **SpaceNet Datasets** — 20,000 km of labeled road networks at spacenet.ai/datasets.
- **CRESI** — End-to-end road network detection pipeline with speed estimation. GitHub: github.com/avanetten/cresi. Outputs routable networks.
- **D-LinkNet** — 1st place DeepGlobe Road Extraction Challenge winner. LinkNet + dilated convolution. GitHub: github.com/zlckanata/DeepGlobe-Road-Extraction-Challenge.
- **DeepOSM** — Train deep learning models with OSM features for road classification. GitHub: github.com/trailbehind/DeepOSM.
- **OpenSatMap** — Fine-grained satellite annotations aligned with nuScenes and Argoverse 2 for AV research.
- **SkyScapes Dataset** — 0.13 m aerial imagery with 12 lane marking categories over Munich.

**Training Data Strategy:** DeepGlobe (8,570 images) and SpaceNet (20,000 km roads) provide ample pre-training. Fine-tune on NAIP with OSM road labels (millions of road segments available). Lane-level training requires ~10,000 manually labeled segments. Total new labeling: ~800 hours for lane-level detail.

**Output Format:** GeoJSON road network: centerlines with lane_count, road_width_m, surface_type, speed_limit_mph. Intersection topology graph. HD map tiles in OpenDRIVE or Lanelet2 format.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | High | Lane-level accuracy from satellite is very challenging |
| Data | Medium | NAIP resolution borderline for lane markings |
| Market | Medium | AV timeline uncertainty affects demand |
| Competitive | High | HERE, TomTom, Mobileye have massive investment |
| Regulatory | Low | Map data is not regulated |
| Accuracy/Liability | High | AV safety requires cm-level accuracy that satellites cannot achieve alone |

### Business Model

**Pricing:** $500–2,000/km for initial extraction. $100–500/km/year for maintenance. Enterprise: $100K–1M/year for metro-area coverage.

**Revenue Potential:** 4.2M miles of US paved roads. At 5% coverage and $300/km: $10M ARR. Massive upside if AV adoption accelerates but significant risk if it stalls.

**Time to Market:** 6–9 months. Road extraction is proven but lane-level detail requires significant new development.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 5 |
| Time to Market | 4 |
| Revenue Potential | 7 |
| Risk Level (10 = lowest) | 3 |
| **Composite** | **4.75** |

---

## Vertical 9: Telecommunications Site Planning

### Product Definition

**Problem Statement:** Telecom carriers spend $50K–150K per cell site on surveys, RF planning, and permitting. Satellite-derived terrain analysis, viewshed modeling, and obstruction mapping can pre-qualify candidate sites, reducing field visits by 40–60%.

**Target Customers:** Mobile carriers (T-Mobile, Verizon, AT&T), tower companies (American Tower, Crown Castle), wireless infrastructure consultants, rural broadband programs (BEAD, RDOF).

**Core API Features:**

- Terrain-based viewshed and line-of-sight analysis
- Obstruction mapping (buildings, tree canopy that block RF propagation)
- Candidate site scoring based on coverage, terrain, and access
- RF propagation modeling overlay (integrating with standard models like Longley-Rice)

**User Stories:**

1. As a **network planner**, I want automated viewshed analysis for 50 candidate sites so I can shortlist the top 10 without field visits.
2. As a **rural broadband program**, I want terrain-aware coverage modeling so I can optimize tower placement to serve the most unserved households per dollar.
3. As a **tower company**, I want obstruction change detection so I can identify new buildings or tree growth that may degrade existing site performance.

**Success Metrics:** Viewshed accuracy > 95% (validated against field surveys), site scoring correlation > 0.85 with RF engineer rankings, processing < 10 minutes per candidate site.

### Technical Approach

**Input Data Sources:**

- **USGS 3DEP LiDAR** — High-resolution DSM and DTM for terrain and obstruction modeling. Already integrated.
- **NAIP** (30–60 cm) — Canopy and building obstruction identification.
- **SRTM** (30 m global) — Terrain baseline where 3DEP is unavailable.
- **FCC Broadband Maps** — Coverage gap identification for site prioritization.
- **OSM** — Building footprints, road access for site accessibility scoring.

**ML Model Approach & Transfer:**

Golf course terrain modeling (elevation profiles for shot planning, tree line obstruction analysis) transfers directly to viewshed and RF obstruction modeling. The tree canopy height estimation model provides the building blocks for RF path loss calculation through vegetation.

**Free Existing Technology:**

- **SPLAT!** — Open-source RF propagation, loss, and terrain analysis tool. Frequency range 20 MHz–20 GHz. GNU GPL v2. Based on Longley-Rice / Irregular Terrain Model.
- **QGIS Viewshed Analysis Plugin** — Calculates visible surface from observer points over DEM. GitHub: github.com/zoran-cuckovic/QGIS-visibility-analysis. Supports binary viewshed, depth below horizon, and horizon analysis.
- **QGIS LoS Tools** — Line-of-sight analysis between points. GitHub: jancaha.github.io/qgis_los_tools.
- **ViewShedR** — Cumulative and subtractive LoS analysis tool.
- **Xarray-Spatial** — Python-based raster analysis including viewshed functions.
- **Signal Server** — Active fork of SPLAT! for modern RF propagation modeling.

**Training Data Strategy:** Viewshed analysis is geometry-based (not ML) — uses DEM + DSM directly. ML is used only for canopy/building obstruction classification, which transfers from the insurance vertical. Minimal additional training: ~1,000 labeled canopy height calibration points.

**Output Format:** Raster viewshed maps (Cloud-Optimized GeoTIFF), GeoJSON candidate site polygons with attributes: viewshed_area_sqkm, population_covered, obstruction_pct, access_score, terrain_suitability. JSON site ranking report.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Low | Viewshed is deterministic geometry, not ML inference |
| Data | Low | 3DEP + NAIP provide excellent inputs |
| Market | Medium | Telecom capex is cyclical |
| Competitive | Medium | Established RF planning tools (Atoll, Planet) exist |
| Regulatory | Medium | Tower permitting varies by municipality |
| Accuracy/Liability | Low | Site pre-qualification is advisory, not final |

### Business Model

**Pricing:** $500–2,000/candidate site for full analysis. $50K–200K/year for enterprise platform with bulk analysis. Rural broadband program contracts: $100K–500K.

**Revenue Potential:** 400,000+ US cell sites with 5G densification driving 2–3x growth. At 5% of new site planning and $1,500/site: $15M ARR potential. BEAD program ($42.5B federal allocation) creates a near-term surge.

**Time to Market:** 3–5 months. Terrain modeling and viewshed are largely deterministic extensions of existing LiDAR processing.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 8 |
| Time to Market | 7 |
| Revenue Potential | 7 |
| Risk Level (10 = lowest) | 7 |
| **Composite** | **7.25** |

---

## Vertical 10: Disaster Damage Assessment

### Product Definition

**Problem Statement:** After major disasters, damage assessment takes weeks using door-to-door inspections. FEMA's Preliminary Damage Assessment process delays federal assistance. Satellite-based building damage classification can accelerate response from weeks to hours.

**Target Customers:** FEMA, state emergency management agencies, insurance catastrophe response teams, humanitarian organizations (Red Cross, WFP), reinsurers.

**Core API Features:**

- Pre/post-disaster building damage classification (undamaged, minor, major, destroyed)
- Flood extent mapping from SAR imagery
- Damage density heatmaps for resource allocation
- Rapid building count and population exposure estimation

**User Stories:**

1. As a **FEMA regional director**, I want automated damage classification within 24 hours of a disaster so I can fast-track federal disaster declarations.
2. As a **catastrophe response team**, I want building-level damage scores overlaid on insurance policy data so I can triage claims and deploy adjusters to the worst-hit areas.
3. As a **humanitarian responder**, I want population displacement estimates based on building destruction so I can pre-position shelter supplies.

**Success Metrics:** Damage classification accuracy > 85% (matching expert assessment), processing within 24 hours of image availability, coverage of all FEMA-declared disasters, building detection recall > 90%.

### Technical Approach

**Input Data Sources:**

- **Maxar Open Data Program** — Free post-disaster very high-resolution imagery for major events.
- **Sentinel-1 SAR** — Flood mapping through clouds. Free, 6-day revisit.
- **Sentinel-2** — Pre-disaster baseline and post-disaster RGB comparison.
- **NAIP** — Pre-disaster high-resolution baseline (already in pipeline).
- **Microsoft Building Footprints** — Pre-disaster building inventory.

**ML Model Approach & Transfer:**

The insurance vertical's building detection model provides the pre-disaster building inventory. Change detection between pre/post imagery (developed for construction monitoring in Vertical 6) provides the damage classification backbone. Fine-tune on the xBD dataset's damage scale (no damage, minor, major, destroyed).

**Free Existing Technology:**

- **xBD Dataset** — 850,736 building annotations across 45,362 km² covering 19 disaster events (6 types) at 0.3 m resolution. 4-level Joint Damage Scale. The gold standard for disaster damage assessment ML.
- **SKAI (Google Research + WFP)** — Open-source ML tool for automatic building damage assessment. 85–98% accuracy matching expert assessments. 13x faster, 77% cheaper than manual. Includes zero-shot pre-trained model. GitHub: github.com/google-research/skai.
- **Microsoft Building Damage Assessment CNN-Siamese** — End-to-end Siamese architecture for pre/post imagery comparison. GitHub: github.com/microsoft/building-damage-assessment-cnn-siamese.
- **NASA FIRMS** — Real-time active fire data from MODIS and VIIRS. 3-hour latency. firms.modaps.eosdis.nasa.gov.
- **SpaceNet 8: Flood Detection** — Flood mapping dataset at spacenet.ai/datasets.
- **PPM-SSNet** — Pyramid Pooling Module-based Semi-Siamese Network. F1 scores: undamaged 0.90, minor 0.41, major 0.65, destroyed 0.70.

**Training Data Strategy:** xBD dataset (850K building annotations) provides comprehensive pre-training across all disaster types. SKAI's pre-trained zero-shot model can be used immediately. Fine-tune on NAIP-baseline + Maxar post-event pairs for US-specific building styles. Total new labeling: minimal (< 100 hours) due to xBD comprehensiveness.

**Output Format:** GeoJSON building polygons with attributes: damage_class (0–3), damage_confidence, pre_post_change_score. Raster damage heatmaps. GeoJSON flood extent polygons. JSON summary statistics per census tract / zip code. PDF situation reports.

### Risk Assessment

| Risk Category | Level | Notes |
|---|---|---|
| Technical | Low | SKAI and xBD provide proven baselines |
| Data | Medium | Post-disaster imagery availability depends on Maxar/tasking |
| Market | Low | Government willingness to pay for speed is high |
| Competitive | Low | Few commercial players; Google SKAI is open-source not commercial |
| Regulatory | Medium | Government procurement processes are slow |
| Accuracy/Liability | High | Misclassified damage affects aid distribution |

### Business Model

**Pricing:** $0.50–2/building for damage classification. $50K–200K per event for rapid response contract. Annual standby contracts: $100K–500K with guaranteed SLA.

**Revenue Potential:** FEMA spends $1B+ annually on disaster response logistics. Insurance catastrophe market is $100B+. At modest government/insurance penetration: $5–15M ARR. Counter-cyclical — revenue spikes during disaster years.

**Time to Market:** 4–6 months. Heavily dependent on building detection from Vertical 2 and change detection from Vertical 6.

### Priority Score

| Criterion | Score (1–10) |
|---|---|
| Tech Transfer | 7 |
| Time to Market | 6 |
| Revenue Potential | 7 |
| Risk Level (10 = lowest) | 6 |
| **Composite** | **6.50** |

---

## Priority Ranking & Phased Roadmap

### Summary Comparison Table

| Rank | Vertical | Tech Transfer | Time to Market | Revenue Potential | Risk (10=low) | Composite |
|------|----------|:---:|:---:|:---:|:---:|:---:|
| 1 | Pool & Structure Detection | 9 | 10 | 6 | 9 | **8.50** |
| 2 | Agriculture / Precision Farming | 9 | 9 | 7 | 6 | **7.75** |
| 3 | Insurance Property Risk | 8 | 7 | 9 | 6 | **7.50** |
| 4 | Real Estate Intelligence | 9 | 6 | 8 | 7 | **7.50** |
| 5 | Telecom Site Planning | 8 | 7 | 7 | 7 | **7.25** |
| 6 | Solar Rooftop Assessment | 7 | 7 | 7 | 6 | **6.75** |
| 7 | Construction Monitoring | 7 | 6 | 8 | 6 | **6.75** |
| 8 | Carbon Credit Verification | 7 | 6 | 8 | 5 | **6.50** |
| 9 | Disaster Damage Assessment | 7 | 6 | 7 | 6 | **6.50** |
| 10 | AV HD Map Creation | 5 | 4 | 7 | 3 | **4.75** |

### Dependency Map

The verticals have significant shared technology dependencies:

```
Golf Pipeline (SAM 2 + NAIP + LiDAR)
├── Building Detection ──► Insurance (V2) ──► Solar (V5) ──► Real Estate (V7)
│                                          └── Disaster (V10)
├── Water Body Detection ──► Pool Detection (V3) ──► Real Estate (V7)
├── Vegetation Segmentation ──► Agriculture (V1) ──► Carbon (V4)
├── Terrain Modeling ──► Telecom (V9)
├── Cart Path Detection ──► AV HD Maps (V8)
└── Change Detection ──► Construction (V6) ──► Disaster (V10)
```

### Phase 1: Months 1–3 — Quick Wins and Foundation

**Verticals:** Pool Detection (V3), Agriculture (V1)

**Rationale:** Both verticals have the highest tech transfer scores (9/10) and fastest time to market. Pool detection is nearly turnkey from golf water hazard detection. Agriculture field boundaries transfer directly from golf fairway segmentation.

**Key Milestones:**

- Month 1: Pool detection MVP — fine-tune SAM 2 on 2,000 pool samples. Achieve > 80% precision. Pilot with 2 county assessor offices.
- Month 1–2: Agriculture field boundary API — adapt field boundary model using FTW dataset (70K samples). Integrate Sentinel-2 temporal stacking.
- Month 2–3: Agriculture crop classification — train Conv-LSTM on CDL labels. Launch beta API.
- Month 3: Pool detection GA — expand to full county analysis. Publish case study showing recovered tax revenue.

**Engineering Resources:** 2 ML engineers, 1 data engineer, 1 product manager.

**Revenue Target:** $200K in pilot contracts.

### Phase 2: Months 4–8 — Building the Property Intelligence Stack

**Verticals:** Insurance (V2), Solar (V5), Real Estate (V7), Telecom (V9)

**Rationale:** Insurance requires building detection which enables Solar and Real Estate. Telecom leverages the existing LiDAR terrain modeling with minimal ML development.

**Key Milestones:**

- Month 4–5: Building detection + roof classification — fine-tune on Microsoft footprints + 15,000 labeled roofs. Integrate FEMA flood zones.
- Month 5–6: Insurance API launch — roof type, condition score, vegetation proximity, flood zone. Pilot with 2 insurtech partners.
- Month 5–6: Telecom viewshed API — integrate SPLAT! and QGIS viewshed tools with 3DEP processing. Pilot with rural broadband program.
- Month 6–7: Solar rooftop assessment — combine building detection + LiDAR slope/azimuth + NREL irradiance. Launch installer API.
- Month 7–8: Real estate property intelligence — aggregate pool detection + building detection + vegetation scoring. Launch proptech API.

**Engineering Resources:** 3 ML engineers, 2 data engineers, 1 frontend engineer, 1 product manager.

**Revenue Target:** $1.5M in annual contracts.

### Phase 3: Months 9–18 — High-Value Specialized Verticals

**Verticals:** Construction (V6), Carbon Credit (V4), Disaster (V10), AV HD Maps (V8)

**Rationale:** These verticals require more specialized development but offer large contract values. Construction and disaster share change detection technology. Carbon credit serves a growing but volatile market. AV mapping is highest risk but highest potential if AV adoption accelerates.

**Key Milestones:**

- Month 9–11: Construction monitoring — deploy Sentinel-2 change detection pipeline. Train milestone classification on LEVIR-CD + custom data. Pilot with 2 construction lenders.
- Month 10–12: Carbon credit MRV — integrate DeepForest for crown detection + GEDI for biomass calibration. Pilot with 1 carbon registry.
- Month 12–14: Disaster damage assessment — integrate SKAI models + xBD training. Establish Maxar Open Data ingestion pipeline. Pilot with state emergency management agency.
- Month 14–18: AV HD map base layer — deploy CRESI road extraction. Train lane-level model on DeepGlobe + custom NAIP labels. Pilot with 1 AV mapping company.
- Month 18: Full platform GA — unified API across all 10 verticals with shared authentication, billing, and monitoring.

**Engineering Resources:** 4 ML engineers, 2 data engineers, 1 DevOps engineer, 2 product managers.

**Revenue Target:** $5M ARR by month 18.

### Total Investment Summary

| Phase | Duration | Team Size | Estimated Cost | Revenue Target |
|-------|----------|-----------|---------------|----------------|
| Phase 1 | Months 1–3 | 4 | $300K | $200K pilots |
| Phase 2 | Months 4–8 | 7 | $800K | $1.5M ARR |
| Phase 3 | Months 9–18 | 9 | $1.8M | $5M ARR |
| **Total** | **18 months** | **9 (peak)** | **$2.9M** | **$5M ARR** |

### Technology Stack Summary

**Foundation Layer (shared across all verticals):**

- Data ingestion: NAIP, Sentinel-2, USGS 3DEP, OSM (existing golf pipeline)
- Segmentation: SAM 2, SatlasPretrain (allenai), Prithvi-EO-2.0 (IBM-NASA)
- Frameworks: TorchGeo (Microsoft), Raster Vision (Azavea), rasterio, GeoPandas
- Compute: Cloud-Optimized GeoTIFFs, GPU inference (NVIDIA T4/A10G)
- Output: GeoJSON vectors, COG rasters, JSON scores, PDF reports

**Vertical-Specific Additions:**

- Agriculture: Conv-LSTM for temporal classification, CropNet integration
- Insurance: ResNet-50 roof classifier, ESA SNAP for SAR flood mapping
- Pool: YOLOv8 detector fine-tuned on NAIP pool signatures
- Carbon: DeepForest pre-trained tree detection, GEDI biomass calibration
- Solar: NREL PVWatts API integration, LiDAR-derived slope/azimuth calculator
- Construction: Siamese change detection network, LEVIR-CD pre-training
- Real Estate: Composite scoring engine aggregating all detection models
- AV Maps: CRESI road network extractor, D-LinkNet segmentation, OpenDRIVE export
- Telecom: SPLAT! RF propagation engine, QGIS viewshed analysis via PyQGIS
- Disaster: SKAI zero-shot model, xBD fine-tuning, Siamese U-Net architecture

---

## Appendix A: Key Open-Source Resources

| Resource | URL | Applicable Verticals |
|----------|-----|---------------------|
| SatlasPretrain | github.com/allenai/satlaspretrain_models | All |
| Prithvi-EO-2.0 | huggingface.co/ibm-nasa-geospatial | All |
| TorchGeo | github.com/microsoft/torchgeo | All |
| Raster Vision | github.com/azavea/raster-vision | All |
| Microsoft Building Footprints | github.com/microsoft/GlobalMLBuildingFootprints | V2, V5, V7, V10 |
| DeepForest | github.com/weecology/DeepForest | V4 |
| SKAI | github.com/google-research/skai | V10 |
| CRESI | github.com/avanetten/cresi | V8 |
| D-LinkNet | github.com/zlckanata/DeepGlobe-Road-Extraction-Challenge | V8 |
| NREL Panel-Segmentation | github.com/NREL/Panel-Segmentation | V5 |
| Fields of The World | fieldsofthe.world | V1 |
| SPLAT! | qsl.net/kd2bd/splat.html | V9 |
| QGIS Viewshed Plugin | github.com/zoran-cuckovic/QGIS-visibility-analysis | V9 |
| OpenForest | github.com/RolnickLab/OpenForest | V4 |

## Appendix B: Free Data Sources

| Dataset | Resolution | Revisit | Coverage | Verticals |
|---------|-----------|---------|----------|-----------|
| NAIP | 30–60 cm | 2–3 years | US | All |
| Sentinel-2 | 10 m | 5 days | Global | V1, V4, V6 |
| Sentinel-1 SAR | 10 m | 6 days | Global | V2, V10 |
| USGS 3DEP LiDAR | Sub-meter | One-time | US (expanding) | V2, V5, V7, V9 |
| Landsat | 30 m | 16 days | Global | V1, V4 |
| USDA CDL | 30 m | Annual | US cropland | V1 |
| NASA GEDI | 25 m footprint | Mission (2019–2023) | ±51.6° latitude | V4 |
| OSM | Vector | Continuous | Global | All |
| Microsoft Buildings | Vector | Periodic | 185+ countries | V2, V5, V7, V10 |
| FEMA NFHL | Vector | Periodic | US | V2 |
| xBD | 0.3 m | Event-based | Global (19 events) | V10 |
| NASA FIRMS | 375 m–1 km | 3 hours | Global | V10 |
