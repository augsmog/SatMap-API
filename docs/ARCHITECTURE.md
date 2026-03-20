# SatMap API Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────┐
│                    API Clients                           │
│   (Agriculture platforms, Insurance systems, Tax         │
│    assessors, Solar installers, etc.)                    │
└──────────────────────┬──────────────────────────────────┘
                       │ REST API
                       ▼
┌─────────────────────────────────────────────────────────┐
│               Node.js + Express Backend                  │
│                                                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────┐  │
│  │ Projects │ │ Analysis │ │ Imagery  │ │ Verticals │  │
│  │   CRUD   │ │   Jobs   │ │  Search  │ │ Registry  │  │
│  └─────┬────┘ └─────┬────┘ └────┬─────┘ └─────┬─────┘  │
│        │             │           │              │         │
│  ┌─────┴─────────────┴───────────┴──────────────┴─────┐  │
│  │        Supabase (PostgreSQL + PostGIS)              │  │
│  │   api_keys, projects, analyses, results, metrics    │  │
│  └────────────────────────────────────────────────────┘  │
│                                                          │
│  ┌────────────────────────────────────────────────────┐  │
│  │           Cloudflare R2 CDN                        │  │
│  │        Analysis results + tile cache               │  │
│  └────────────────────────────────────────────────────┘  │
└──────────────────────┬──────────────────────────────────┘
                       │ subprocess (child_process.spawn)
                       ▼
┌─────────────────────────────────────────────────────────┐
│              Python ML Pipeline                          │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │         Vertical Profile System                   │   │
│  │  golf.py │ pool_detection.py │ agriculture.py     │   │
│  └──────────────────────┬───────────────────────────┘   │
│                         │                                │
│  ┌─────────┐ ┌─────────┴─┐ ┌─────────┐ ┌───────────┐  │
│  │ 01_Fetch│ │02_Segment │ │03_Label  │ │ 04_Eval   │  │
│  │ Imagery │ │  (NDVI)   │ │ (OSM)    │ │ (IoU)     │  │
│  └────┬────┘ └───────────┘ └──────────┘ └───────────┘  │
│       │                                                  │
│  ┌────┴─────────────────────────────────────────────┐   │
│  │  Data Sources (free, no keys needed)              │   │
│  │  NAIP (0.6m) │ Sentinel-2 (10m) │ USGS 3DEP     │   │
│  │  OSM vectors  │ USDA CDL         │ FEMA NFHL     │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

## Vertical Profile System

Each industry vertical plugs into the generic pipeline via a `VerticalProfile`:

| Vertical | Class IDs | Imagery | Tile Size | Transfer From Golf |
|----------|-----------|---------|-----------|-------------------|
| Golf | fairway, green, bunker, water, tee | NAIP | 1500m | (base) |
| Pool Detection | pool, building, patio, vegetation | NAIP | 500m | water hazard → pool |
| Agriculture | field, boundary, water, building, tree | NAIP + Sentinel-2 | 3000m | fairway → field |
| Insurance | building, roof, vegetation, flood | NAIP + Sentinel-1 | 500m | structure detection |
| Solar | roof_facet, panel, shade, building | NAIP + LiDAR | 500m | building detection |

## Data Flow: Analysis Job

1. Client sends `POST /api/analysis/run` with project_id, AOI polygon, and params
2. Server creates analysis record (status: `queued`)
3. Server spawns Python pipeline subprocess with `--vertical` flag
4. Pipeline loads appropriate `VerticalProfile`
5. Pipeline executes: fetch imagery → segment → label → evaluate → export GeoJSON
6. Server stores results in `analysis_results` table (status: `completed`)
7. Client polls `GET /api/analysis/:id` or receives webhook callback

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Node.js + Express |
| Server DB | Supabase (PostgreSQL + PostGIS) |
| ORM | Drizzle |
| ML Pipeline | Python (rasterio, numpy, scikit-image) |
| Satellite Data | NAIP, Sentinel-2 via Planetary Computer STAC |
| AI | Claude API (analysis assistant) |
| CDN | Cloudflare R2 |

## Dependency Map (Vertical Build Order)

```
Golf Pipeline (SAM 2 + NAIP + LiDAR)
├── Water Detection ──► Pool Detection (V3)  ──► Real Estate (V7)
├── Building Detection ──► Insurance (V2) ──► Solar (V5) ──► Disaster (V10)
├── Vegetation Segmentation ──► Agriculture (V1) ──► Carbon (V4)
├── Terrain Modeling ──► Telecom (V9)
├── Cart Path Detection ──► AV HD Maps (V8)
└── Change Detection ──► Construction (V6) ──► Disaster (V10)
```
