# FairwayIQ Satellite/Aerial Imaging Pipeline Research
## Building High-Quality Golf Course Maps at Near-Zero Cost

*Research compiled March 19, 2026*

---

## Table of Contents

1. [Free Satellite & Aerial Imagery Sources](#1-free-satellite--aerial-imagery-sources)
2. [Free Elevation & Terrain Data](#2-free-elevation--terrain-data)
3. [Open-Source ML Tools for Feature Extraction](#3-open-source-ml-tools-for-feature-extraction)
4. [Training Data & Model Approaches](#4-training-data--model-approaches)
5. [Cost Analysis](#5-cost-analysis)
6. [Industry Landscape: How Golf Apps Get Their Maps](#6-industry-landscape)
7. [Recommended Architecture](#7-recommended-architecture)
8. [Sources & References](#8-sources--references)

---

## 1. Free Satellite & Aerial Imagery Sources

### 1.1 NAIP (USDA) — THE PRIMARY CHOICE

NAIP is the single most important free data source for US golf course mapping due to its sub-meter resolution and public domain licensing.

| Attribute | Detail |
|-----------|--------|
| **Resolution** | 60cm (standard since 2018); 30cm for ~50% of states in 2025 |
| **Spectral Bands** | 4-band: RGB + Near-Infrared (NIR) |
| **Update Cycle** | Every 1–2 years per state (June–August acquisition) |
| **Coverage** | Contiguous US only |
| **License** | **Public domain** — unrestricted commercial use, no attribution required |
| **Data Format** | GeoTIFF, JPEG2000, Cloud-Optimized GeoTIFF |

**Access Methods:**

- **AWS S3 (Free in us-west-2)**:
  - `s3://naip-analytic` — 4-band (RGB + NIR) in MRF format
  - `s3://naip-source` — 4-band in uncompressed GeoTIFF
  - `s3://naip-visualization` — 3-band RGB in Cloud-Optimized GeoTIFF
  - Coverage: 2010–2023
  - **Free within us-west-2 region; Requester Pays for egress outside region**

- **Google Earth Engine**: Dataset ID `USDA/NAIP/DOQQ` (free for noncommercial; paid for commercial)

- **USGS EarthExplorer**: https://earthexplorer.usgs.gov/

- **NAIP Hub Site**: https://naip-usdaonline.hub.arcgis.com/

**Why NAIP is ideal**: At 60cm resolution, individual fairways, greens, bunkers, tee boxes, and cart paths are clearly distinguishable. The NIR band enables NDVI vegetation analysis (distinguishing maintained turf from rough). Completely free with no commercial restrictions.

---

### 1.2 Sentinel-2 (ESA/Copernicus)

Useful as a supplementary layer for time-series vegetation analysis and global coverage (for international courses).

| Attribute | Detail |
|-----------|--------|
| **Resolution** | 10m (visible + NIR), 20m (red edge + SWIR), 60m (atmospheric) |
| **Spectral Bands** | 13 bands total |
| **Revisit Frequency** | 5 days (dual satellite constellation) |
| **Coverage** | Global |
| **License** | CC BY-SA 3.0 IGO — commercial use allowed with attribution |

**API Access:**

- **Sentinel Hub API**: OAuth2 authentication, `https://services.sentinel-hub.com/`
- **Copernicus Data Space Ecosystem (CDSE) STAC API**: Free with monthly quotas (12TB transfer, 50K COG requests, 10K openEO credits)
- **Python package**: `sentinelhub-py`

**Limitation**: 10m resolution is too coarse for individual golf features (a green is ~20-30m across, only 2-3 pixels). Best for vegetation health monitoring over time.

---

### 1.3 Landsat 8/9 (USGS/NASA)

| Attribute | Detail |
|-----------|--------|
| **Resolution** | 30m multispectral, 15m panchromatic |
| **Revisit** | 16 days (8 days combined L8+L9) |
| **Coverage** | Global |
| **License** | Public domain — unrestricted |
| **API** | USGS M2M API at `https://m2m.cr.usgs.gov/`, also on AWS S3 |

**Limitation**: 30m is far too coarse for golf course features. A typical green would be a single pixel. Only useful for broad land-use context.

---

### 1.4 Google Earth Engine (GEE)

| Attribute | Detail |
|-----------|--------|
| **What it is** | Cloud-based analysis platform hosting Sentinel-2, Landsat, NAIP, MODIS, SRTM, and hundreds of other datasets |
| **Free tier** | Noncommercial research only |
| **Commercial use** | Requires paid license (pricing not public, negotiated with Google) |
| **New quota system** | Effective April 27, 2026 — all noncommercial projects must select a quota tier |

**Critical note**: For FairwayIQ (a commercial product), GEE would require a paid commercial license. However, NAIP data can be accessed directly from AWS S3 without GEE.

---

### 1.5 State & County GIS Portals

Many US states offer free high-resolution orthophotography that can be **better than NAIP**:

| State | Resolution | Access |
|-------|-----------|--------|
| Florida | 1ft (30cm) | State GIS repositories |
| Texas | 0.5–1.0m | TxGIO (Texas Geographic Information Office) |
| New York | Variable (high-res) | NY Statewide Orthoimagery Program |
| New Jersey | 1.0m+ | NJGIN |
| California | Variable | County GIS repositories |

Licensing is typically public domain or unrestricted. Coverage varies by state/county.

---

### 1.6 Other Sources

| Source | Resolution | Use Case | Limitation |
|--------|-----------|----------|------------|
| **ESRI World Imagery** | 1m+ in many areas | Quick reference | Check redistribution terms |
| **Bing Maps Aerial** | 1–15m variable | Visual reference | Display only, no data extraction |
| **Maxar Open Data** | 31–46cm | Disaster response only | Not for routine mapping |
| **Planet Labs** | 3–5m commercial | No free tier remaining | NICFI program ended Jan 2025 |

---

### Imagery Source Comparison Summary

| Source | Resolution | Cost | Commercial OK | Global | Best For |
|--------|-----------|------|---------------|--------|----------|
| **NAIP** | 30–60cm | Free | Yes | US only | **Primary layer — all features detectable** |
| **State GIS** | 30cm–1m | Free | Usually | State-specific | Enhancement where available |
| **Sentinel-2** | 10m | Free | Yes (attr.) | Yes | Time-series vegetation analysis |
| **Landsat** | 15–30m | Free | Yes | Yes | Context only |
| **GEE** | Multiple | Free (non-comm) | Paid | Yes | Analysis platform |

---

## 2. Free Elevation & Terrain Data

### 2.1 USGS 3DEP LiDAR — THE KEY SOURCE

The 3D Elevation Program provides the highest-quality free elevation data available for US golf courses.

**Quality Levels:**

| Level | Point Density | Vertical Accuracy (RMSEz) | Golf Green Capability |
|-------|--------------|---------------------------|----------------------|
| **QL0** | ≥8.0 pts/m² | ≤5 cm | Excellent — can resolve ½-inch contours |
| **QL1** | ≥8.0 pts/m² | ≤10 cm | Good — can capture green undulations |
| **QL2** | ≥2.0 pts/m² | ≤10 cm | Marginal — ~0.7m point spacing |

**Can it resolve golf green contours?** Yes, at QL0-QL1. With 8+ points/m² and 5cm vertical accuracy, the data can capture 0.1-foot resolution elevation models on green surfaces. This is sufficient to map the subtle 0.5–2 foot elevation changes typical of putting greens.

**Coverage**: Conterminous US, Hawaii, and territories (8-year collection cycle)

**Access Methods:**

- **AWS S3**:
  - `s3://usgs-lidar-public` — Entwine Point Tiles (EPT) format, free access
  - `s3://usgs-lidar` — Raw LAZ/LAS 1.4 format, Requester Pays

- **The National Map (TNM) API**: RESTful service for 1m, 10m, 30m DEMs

- **OpenTopography API**: Access to 3DEP rasters (rate limits: 200 calls/24hrs academic, 50 non-academic)

---

### 2.2 State/County LiDAR Programs

Many states have free high-resolution LiDAR beyond what's in 3DEP:

- **South Carolina**: All 46 counties covered, free
- **Texas**: Statewide coverage on DataHub, free
- **Vermont**: Statewide via Open Geodata Portal
- **Minnesota**: Statewide high-resolution
- **Wisconsin**: Via GeoData@Wisconsin portal
- **Illinois**: Tile-level or county bulk downloads
- **Florida**: FDEM Coastal LiDAR Project

**Finding State Data**: Use the US Interagency Elevation Inventory (USIEI) — a NOAA/USGS collaborative index of all high-accuracy elevation data nationwide.

---

### 2.3 Other Elevation Sources

| Source | Resolution | Golf Green Capable? | Access |
|--------|-----------|-------------------|--------|
| **SRTM** | 30m (US) / 90m (global) | No — far too coarse | NASA Earthdata, GEE |
| **Copernicus DEM GLO-30** | 30m | No | CDSE |
| **Copernicus EEA-10** | 10m | No (EU only, public authorities) | CDSE |
| **ALOS World 3D** | 30m | No | JAXA, free for commercial use |

**Bottom line**: Only USGS 3DEP LiDAR at QL0-QL1 has sufficient resolution for golf green contours. SRTM, Copernicus, and ALOS are all too coarse.

---

### 2.4 Processing LiDAR into Contour Maps

**Recommended Toolchain:**

1. **PDAL** (Point Data Abstraction Library) — Open-source, 100+ processing stages, JSON pipeline config
   - Filter point clouds, classify ground returns, generate DEMs

2. **GDAL** — `gdal_contour` generates vector contour lines from raster DEMs
   - Specify contour interval with `-i` flag
   - Outputs shapefiles with elevation attributes

3. **LAStools** — `las2dem` rasters point clouds via TIN, `las2iso` extracts contour lines
   - Note: Hybrid licensing (some components commercial)

**Pipeline**: Raw LAS/LAZ → PDAL (filter/classify) → DEM raster → GDAL gdal_contour → Vector contour shapefiles

---

## 3. Open-Source ML Tools for Feature Extraction

### 3.1 Segment Anything Model (SAM) by Meta

SAM is the most promising starting point for golf course feature segmentation.

**Capabilities on Geospatial Imagery:**
- Proven effective on satellite/aerial imagery for zero-shot and one-shot segmentation
- Can segment buildings, roads, vegetation, water bodies from aerial images
- Fine-tuning with LoRA adapters reduces trainable parameters by ~90%
- Typically requires only 100–500 labeled examples after fine-tuning

**SAM 2 Improvements:**
- SAM2-ARAFNet adds lightweight adapters for multi-scale semantic representation
- Fine-tuned versions with LoRA + CLIP/SigLIP encoders for aerial image adaptation
- Strong boundary delineation when fine-tuned for remote sensing

**Key Tool — SamGeo:**
- Python package: `segment-geospatial` (https://github.com/opengeos/segment-geospatial)
- Integrates with leafmap, rasterio, geopandas
- Accepts point coordinates, bounding boxes, text prompts as inputs
- Outputs vector/raster formats
- MIT license

---

### 3.2 Geospatial Foundation Models

**Prithvi-EO-2.0 (NASA/IBM):**
- 300M/600M parameter transformer models pre-trained on 1TB+ HLS satellite imagery (4.2M global samples)
- 8% improvement over v1.0; 75.6% avg score on GEO-bench
- Label efficiency: 90% reduction in samples yields only marginal performance drops
- Fine-tunable via **TerraTorch** toolkit
- Hugging Face: `ibm-nasa-geospatial`

**TerraTorch (Geospatial FM Toolkit):**
- GitHub: `terrastackai/terratorch`
- PyTorch Lightning-based fine-tuning for semantic segmentation, regression, classification, object detection
- No-code YAML configuration or Python scripts
- Supports Prithvi, SatMAE, ScaleMAE backbones
- Apache 2.0 license

**Clay Foundation Model:**
- Vision Transformer with MAE self-supervised learning
- Adapted for geospatial/temporal relations

---

### 3.3 TorchGeo (Microsoft)

- GitHub: `microsoft/torchgeo`
- **94 foundation model weights** available
- **126 data loaders** for geospatial datasets (BigEarthNet, Million-AID, SeCo, SSL4EO-S12)
- First library providing pre-trained models for all Sentinel-2 bands
- Composable data loaders, geospatial samplers, multispectral transforms
- Apache 2.0 license

---

### 3.4 Raster Vision

- GitHub: `azavea/raster-vision`
- PyTorch-based framework for deep learning on satellite/aerial imagery
- Supports chip classification, semantic segmentation, object detection
- Low-code pipeline configuration
- Full workflow from geo-referenced input to geo-referenced output
- Apache 2.0 license

---

### 3.5 Core Processing Libraries

| Library | Purpose | License |
|---------|---------|---------|
| **Rasterio** | Pythonic geospatial raster I/O (wraps GDAL) | BSD 3-Clause |
| **GDAL** | Format translation, reprojection, processing | MIT/X |
| **Shapely** | Geometric operations on vector data | BSD 3-Clause |
| **GeoPandas** | Spatial data manipulation in DataFrames | BSD 3-Clause |
| **PDAL** | Point cloud processing | BSD |

---

### 3.6 OpenStreetMap for Course Boundaries

OSM contains golf course data that can bootstrap the pipeline:

**Available Tags:**
- `leisure=golf_course` — Course boundaries
- `golf=*` — Specific features (tees, fairways, greens, bunkers, water hazards)
- Coverage: ~40,000+ courses globally

**Overpass API:**
- Read-only API for custom OSM data subsets
- Interactive query builder: **Overpass Turbo** (https://overpass-turbo.eu/)
- Query all `leisure=golf_course` within a bounding box, then extract sub-features

**Use Case**: Use OSM boundaries as initial crop regions for satellite imagery, then apply ML segmentation within those boundaries.

---

### 3.7 Golf-Course-Specific ML Research

**DeepGolf Framework:**
- Integrates geographic information with deep neural networks
- Three modules: geographic query, detection, fine extraction
- Dual-Path Difference Fusion Enhancement (DPDFE) network
- **89.8% accuracy** identifying golf courses
- Reduced search areas by 95.5–98.9%
- Published on ScienceDirect

**MUSIC4GC Dataset:**
- MUltiband Satellite Imagery for Golf Course Classification
- 375MB dataset with training/validation/test splits
- Multispectral satellite image patches (positive/negative)
- GitHub: `gistairc/MUSIC4GC`

**Hugging Face:**
- `bethecloud/golf-courses` — High-quality golf course images for fine-tuning

---

## 4. Training Data & Model Approaches

### 4.1 Segmentation Architectures

| Architecture | Training Data Needed | Strengths | Best For |
|-------------|---------------------|-----------|----------|
| **SAM + LoRA fine-tuning** | 100–500 examples | Minimal data, strong zero-shot | Initial prototype |
| **U-Net** | 100–500 images | Skip connections preserve spatial detail | Medical/satellite segmentation |
| **SegFormer** | 500–1000 images | Transformer-based, 88–90% mIoU on satellite | High-accuracy production |
| **DeepLab V3+** | 1000+ images | Multi-scale context via atrous convolutions | Large-scale deployment |
| **UNetFormer** | 500+ images | Transformer-enhanced U-Net | Efficient segmentation |

**Recommendation**: Start with SAM + LoRA fine-tuning (lowest data requirement), then graduate to SegFormer or UNetFormer for production.

---

### 4.2 What to Segment

Target classes for golf course feature extraction:

| Feature | Visual Characteristics | NDVI Signature | Difficulty |
|---------|----------------------|----------------|------------|
| **Greens** | Smooth, bright green, oval/irregular | High NDVI, uniform | Medium |
| **Fairways** | Elongated green strips | High NDVI, less uniform | Easy |
| **Bunkers** | Bright white/tan irregular shapes | Very low NDVI (sand) | Easy |
| **Water Hazards** | Dark blue/black, irregular | Negative NDVI | Easy |
| **Tee Boxes** | Small rectangular green patches | High NDVI | Hard (small) |
| **Cart Paths** | Thin gray/white lines | No NDVI | Hard (narrow) |
| **Rough** | Darker green, less maintained | Medium NDVI | Medium |

---

### 4.3 Transfer Learning Approach

**Challenge**: Golf courses historically show poor accuracy in generic land-use transfer learning (similar spectral signatures to parks, cemeteries, sports fields).

**Solution — Domain-Specific Pipeline:**

1. **Pre-train** on a geospatial foundation model (Prithvi-EO-2.0 or Clay)
2. **Fine-tune** on golf-course-specific data using MUSIC4GC + custom annotations
3. **Use geographic context** (OSM boundaries) to constrain the search space, as DeepGolf demonstrated

**Label Efficiency with Foundation Models**: Prithvi-EO-2.0 showed that a 90% reduction in labeled samples yields only marginal performance drops — meaning ~50–100 well-labeled golf course images could be sufficient.

---

### 4.4 Annotation Strategy

**Tools:**

| Tool | Best For | Free Tier |
|------|----------|-----------|
| **Label Studio** | Multi-type labeling, cloud sync, pre-annotations | Yes (open source) |
| **CVAT** | Image/video annotation, instance segmentation | Yes (open source) |
| **Labelbox** | Enterprise geospatial (tiled imagery) | Free tier available |

**Annotation Approach:**
1. Load NAIP imagery tiles into Label Studio
2. Use SAM's interactive segmentation as a pre-annotation step (click on a green → auto-segment)
3. Human annotators refine boundaries and assign class labels
4. Export as GeoJSON or COCO format

**Weakly Supervised Alternatives:**
- Bounding box annotations (10x faster than pixel masks)
- Point-level labels with SAM propagation
- Image-level labels with class activation maps

---

### 4.5 Synthetic Data Generation

**Approaches for geospatial ML:**
- Conditional GANs synthesize multispectral satellite images from land use/land cover maps
- Style transfer networks for domain adaptation
- 3D rendering engines (Unreal Engine, Unity) for photorealistic satellite-view simulations
- Randomized variations in lighting, seasonal appearance, and resolution

**Practical value**: Can augment limited real training data, especially for rare features (very small bunkers, unusual water hazard shapes).

---

## 5. Cost Analysis

### 5.1 Truly Free Resources

| Resource | Cost | Notes |
|----------|------|-------|
| NAIP imagery (AWS us-west-2) | $0 | Requester Pays outside region |
| USGS 3DEP LiDAR (AWS public) | $0 | EPT format |
| Sentinel-2 (CDSE) | $0 | Monthly quotas (12TB transfer) |
| OpenStreetMap data | $0 | ODbL license |
| SAM / SamGeo | $0 | MIT license |
| TorchGeo | $0 | Apache 2.0 |
| Prithvi-EO-2.0 | $0 | Apache 2.0 |
| TerraTorch | $0 | Apache 2.0 |
| Rasterio / GDAL / PDAL | $0 | Open source |
| Label Studio / CVAT | $0 | Open source |

**Hidden costs**: AWS egress charges if accessing NAIP from outside us-west-2, Google Earth Engine commercial license, some LAStools components require commercial license.

---

### 5.2 Compute Costs for ML at Scale

**Scenario: Processing ~30,000 US Golf Courses**

**Imagery Preparation:**
- Average golf course area: ~0.5–1 km²
- NAIP tile covering a course: ~50–200 MB
- Total imagery storage: ~1.5–6 TB
- **S3 storage**: ~$35–140/month at $0.023/GB

**ML Inference:**
- GPU instances (AWS):
  - g4dn.xlarge (T4 GPU): ~$0.53/hour
  - g5.xlarge (A10G GPU): ~$1.01/hour
  - With Spot pricing: up to 90% discount → ~$0.05–0.10/hour
- Estimated inference time per course: 1–5 minutes
- 30,000 courses × 5 min = 2,500 GPU-hours
- **Cost at Spot pricing: ~$125–250**

**Training:**
- Fine-tuning SAM/Prithvi on ~500 labeled examples: ~10–50 GPU-hours
- **Cost: ~$5–50 (Spot pricing)**

**Total Annual Compute**: ~$200–500 for initial processing; much less for incremental updates.

---

### 5.3 Build vs. Buy Comparison

**Option A: Build Your Own Pipeline (Free Data + Open-Source ML)**

| Item | One-Time Cost | Annual Cost |
|------|--------------|-------------|
| Imagery (NAIP + Sentinel-2) | $0 | $0 |
| Elevation (3DEP LiDAR) | $0 | $0 |
| ML training compute | $50–200 | $50 (retraining) |
| ML inference (30K courses) | $200–500 | $200 (updates) |
| Storage (S3) | — | $500–2,000 |
| Annotation labor (500 images) | $2,000–5,000 | $500 (maintenance) |
| Engineering time | 3–6 months | Ongoing maintenance |
| **Total** | **~$3,000–6,000 + eng time** | **~$1,000–3,000** |

**Option B: License Commercial Course Map Data**

| Provider | Coverage | Estimated Annual Cost |
|----------|---------|----------------------|
| GolfLogix Map Server | 8,000+ courses | $10,000–50,000+/year (estimated) |
| iGolf Solutions | 40,000+ courses | Contact for pricing |
| Maps4Golf | 39,000+ courses | Multiple models, contact |
| GolfAPI.io | 42,000+ courses | Contact for pricing |
| GolfCourseAPI | ~30,000 courses | Free (basic data only) |

**Option C: Purchase Commercial Satellite Imagery**

| Provider | Resolution | Cost per km² | 30K Courses (~15K km²) |
|----------|-----------|-------------|----------------------|
| Airbus Archive | 50cm | €3.80/km² | ~€57,000 ($62K) |
| Maxar WorldView-3 | 30cm | ~$29/km² | ~$435,000 |
| Kompsat | 1m | ~$8/km² | ~$120,000 |

**Verdict**: Building from free data is dramatically cheaper. NAIP at 60cm is comparable in resolution to Airbus 50cm archive imagery — and it's free.

---

### 5.4 Platform API Costs (for Serving Maps)

| Platform | Relevant Tier | Price |
|----------|--------------|-------|
| Google Maps Platform | Satellite tiles | $2–7/1,000 requests |
| Mapbox | Static Images API | $1/1,000 requests (50K free/month) |
| Mapbox | Raster Tiles | Usage-based |
| Self-hosted (MapTiler, TileServer) | N/A | Compute + storage only |

**Recommendation**: Self-host processed tiles on S3 + CloudFront to avoid per-request API costs at scale.

---

## 6. Industry Landscape

### 6.1 How Existing Golf Apps Get Maps

| App | Courses | Data Method |
|-----|---------|------------|
| **18Birdies** | 35,000+ | Google Maps satellite imagery + manual verification of every tee, landing zone, hole |
| **Arccos** | 40,000+ | Custom AI-powered mapping + real-time environmental adjustments |
| **GolfLogix** | 8,000+ | 22+ years of mapping experience, slope-adjusted distances |
| **Hole19** | 42,000+ | Not specified publicly |
| **Golfshot** | 40,000+ | Not specified publicly |

**Key insight**: 18Birdies uses satellite imagery + human verification — essentially the same approach FairwayIQ would take, but FairwayIQ can automate the verification step with ML.

**Accuracy benchmark**: Golf GPS apps typically achieve 1–2 yards accuracy.

---

### 6.2 Specialized Golf Mapping Companies

- **Maps4Golf**: 39,000+ courses, proprietary licensing
- **CourseVision**: 20+ years of golf course mapping for superintendents
- **GreenKeeper**: CIS integration with geospatial data, multispectral drone imagery for plant health
- **GLFR**: Greenkeeper mapping tools

---

### 6.3 Open Source Golf Projects

| Project | Description | URL |
|---------|-------------|-----|
| **OSMGolf** | Distance-to-hole app using OpenStreetMap | github.com/leif81/osmgolf |
| **ACE** | Free browser-based golf GPS using OSM | — |
| **GolfPS Android** | Open source GPS app | GitHub |
| **OpenGolfSim Course Terrain Tool** | Automates LiDAR/terrain sourcing for golf | github.com/OpenGolfSim/course-terrain-tool |
| **OpenDGCourseDB** | Disc golf course database | GitHub |

---

### 6.4 Agricultural Remote Sensing Parallels

The agricultural sector solves a nearly identical problem — segmenting field features from satellite imagery:

- **Crop segmentation**: U-Net, DeepLab, SegFormer architectures segment crop types from Sentinel-2/NAIP
- **NDVI analysis**: Same vegetation indices used for turf health apply to golf courses
- **MCSNet**: Integrates high-res imagery + time-series NDVI for multi-source crop segmentation
- **Transfer opportunity**: Models trained on agricultural segmentation transfer well to golf course features (both involve distinguishing maintained vegetation types)

---

## 7. Recommended Architecture

### 7.1 Data Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA ACQUISITION                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  OSM Overpass API ──→ Course boundaries (GeoJSON)            │
│         │                                                    │
│         ▼                                                    │
│  NAIP (AWS S3) ──→ Crop imagery to course bounds (60cm RGB+NIR) │
│         │                                                    │
│         ▼                                                    │
│  USGS 3DEP (AWS) ──→ LiDAR point cloud for course area      │
│         │                                                    │
│         ▼                                                    │
│  Sentinel-2 (CDSE) ──→ Time-series NDVI (optional)          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                    ML SEGMENTATION                            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  NAIP imagery ──→ SAM 2 (LoRA fine-tuned) ──→ Feature masks │
│       or         Prithvi-EO-2.0 (via TerraTorch)            │
│       or         SegFormer / UNetFormer                      │
│                                                              │
│  Output classes:                                             │
│    • Greens    • Fairways   • Bunkers                       │
│    • Water     • Tee boxes  • Cart paths                    │
│    • Rough     • Trees/OB                                    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                    ELEVATION PROCESSING                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  LiDAR (LAS/LAZ) ──→ PDAL (filter, classify ground)        │
│         │                                                    │
│         ▼                                                    │
│  DEM raster ──→ GDAL gdal_contour ──→ Contour vectors      │
│         │                                                    │
│         ▼                                                    │
│  Merge with segmentation masks:                              │
│    • Green contours (0.5ft intervals)                        │
│    • Fairway elevation profiles                              │
│    • Bunker depth maps                                       │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                    MAP GENERATION                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Feature masks + contours ──→ Vector tile generation         │
│         │                                                    │
│         ▼                                                    │
│  Self-hosted on S3 + CloudFront                              │
│  Served via Mapbox GL JS or MapLibre in the app              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 7.2 Phased Approach

**Phase 1 — Proof of Concept (2–4 weeks)**
- Pull NAIP imagery for 10 golf courses via AWS S3
- Use OSM Overpass API to get course boundaries
- Apply SamGeo with point prompts to segment features
- Manually label 50 course images in Label Studio
- Evaluate accuracy

**Phase 2 — Model Training (4–6 weeks)**
- Label 200–500 course images (use SAM pre-annotations to speed up)
- Fine-tune SAM 2 with LoRA on golf course features
- Or fine-tune Prithvi-EO-2.0 via TerraTorch
- Add 3DEP LiDAR processing for elevation/contours
- Target: >85% mIoU on test set

**Phase 3 — Scale to All US Courses (4–8 weeks)**
- Process all ~15,000–30,000 US golf courses
- Use OSM + golf course databases for course list
- Batch process on AWS Spot instances
- Human QA on flagged/low-confidence results
- Estimated compute cost: $200–500

**Phase 4 — Continuous Improvement**
- Update when new NAIP imagery released (every 1–2 years)
- Retrain model on corrections from QA
- Add Sentinel-2 time-series for seasonal monitoring
- Expand to international courses (lower resolution, Sentinel-2 based)

---

## 8. Sources & References

### Imagery Sources
- Sentinel Hub Documentation: https://docs.sentinel-hub.com/
- Copernicus Data Space Ecosystem: https://dataspace.copernicus.eu/
- USGS Landsat: https://www.usgs.gov/landsat-missions/
- USGS EarthExplorer: https://earthexplorer.usgs.gov/
- NAIP on AWS: https://registry.opendata.aws/naip/
- NAIP USDA Hub: https://naip-usdaonline.hub.arcgis.com/
- Google Earth Engine: https://developers.google.com/earth-engine/

### Elevation Data
- USGS 3DEP Quality Levels: https://www.usgs.gov/3d-elevation-program/topographic-data-quality-levels-ql
- USGS 3DEP on AWS: https://registry.opendata.aws/usgs-lidar/
- OpenTopography: https://opentopography.org/
- PDAL Documentation: https://pdal.io/
- GDAL gdal_contour: https://gdal.org/en/stable/programs/gdal_contour.html

### ML Tools & Models
- SamGeo: https://github.com/opengeos/segment-geospatial
- TorchGeo: https://github.com/microsoft/torchgeo
- Raster Vision: https://github.com/azavea/raster-vision
- TerraTorch: https://github.com/terrastackai/terratorch
- Prithvi-EO on Hugging Face: https://huggingface.co/ibm-nasa-geospatial
- MUSIC4GC Dataset: https://github.com/gistairc/MUSIC4GC

### Golf Course Data
- OSM Golf Course Tag: https://wiki.openstreetmap.org/wiki/Tag:leisure=golf_course
- Overpass API: https://wiki.openstreetmap.org/wiki/Overpass_API
- DeepGolf (ScienceDirect): https://www.sciencedirect.com/science/article/pii/S156984322500041X

### Industry
- 18Birdies: https://18birdies.com/
- GolfLogix Map Licensing: https://www.golflogix.com/page/map-licensing-inquiries/
- Maps4Golf: https://maps4golf.com/
- GolfAPI.io: https://golfapi.io/

### Research Papers
- SAM for Remote Sensing: https://arxiv.org/abs/2306.16623
- Prithvi-EO-2.0: https://arxiv.org/html/2504.17397v1
- TerraTorch: https://arxiv.org/abs/2503.20563
- GEO-Bench-2: https://arxiv.org/html/2511.15658v2
