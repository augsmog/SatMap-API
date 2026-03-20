# CLAUDE.md — SatMap API

## Build & Run
- `cd server && npm run dev` — start backend dev server (port 3001)
- `cd server && npm run typecheck` — TypeScript check
- `cd server && npm test` — run backend tests
- `cd pipeline && python run_pipeline.py --vertical golf --help` — pipeline help
- `cd pipeline && python run_pipeline.py --vertical pool_detection --courses input.csv` — run pool detection

## Code Style
- TypeScript strict mode, ESM modules only
- Feature-based folder structure (not file-type-based)
- Biome for lint/format (run from project root)
- Maximum file length: 300 lines. Decompose if exceeded.
- Maximum function length: 50 lines. Extract helpers if exceeded.

## Architecture
- **Monorepo:** `server/` (Node/Express API), `pipeline/` (Python ML), `packages/shared-types/`
- **API-first:** RESTful API serving geospatial analysis across multiple industry verticals
- **Vertical Profile System:** Each vertical (golf, pool detection, agriculture, etc.) provides its own config, class definitions, and processing rules via a pluggable profile
- **Pipeline:** Python subprocess spawned by server — fetch imagery → segment → label → evaluate → export GeoJSON
- **Async jobs:** Analysis requests return job IDs; clients poll or receive webhooks

## Module Boundary Rules
- Each feature lives in `src/features/{name}/` with its own types, components, and logic
- Features export ONLY through `index.ts`. No importing another feature's internals.
- Cross-feature communication goes through `shared/types/`, `shared/store/`, or `shared/utils/`
- If implementing Feature A requires changing Feature B's internals, STOP and refactor the boundary first

## Database Rules
- NEVER modify schema directly. Always create a numbered migration file.
- PostgreSQL migrations via Drizzle in `server/src/shared/db/migrations/`
- EVERY migration must be reversible (include both up and down).

## Environment Variables
- `.env` files are NEVER committed. `.env.example` IS committed.
- All secrets in env vars, never in code.

## Key Files
- `packages/shared-types/` — Shared TypeScript type definitions
- `pipeline/verticals/base.py` — Abstract VerticalProfile base class
- `pipeline/config.py` — Pipeline configuration (vertical-agnostic)
- `pipeline/run_pipeline.py` — Pipeline orchestrator
- `pipeline/utils/geo.py` — Geospatial utilities
- `autumn8me-geospatial-prd.md` — Full platform PRD (10 verticals)

@docs/ARCHITECTURE.md
