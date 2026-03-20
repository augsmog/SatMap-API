# AGENTS.md — SatMap API

## Read This First
1. CLAUDE.md — project rules and conventions
2. docs/ARCHITECTURE.md — system architecture and data flow
3. autumn8me-geospatial-prd.md — full platform PRD (10 verticals)
4. packages/shared-types/ — all TypeScript type definitions

## Core Engineering Rules
1. Keep changes targeted and production-safe
2. Update tests when behavior changes
3. Run full verification before claiming done:
   `cd server && npm run typecheck && npm test`
4. Preserve existing behavior unless the task explicitly requires change
5. Avoid monolithic files — decompose from day one
6. Every external API call MUST use retry with exponential backoff

## Definition of Done
- Behavior matches PRD spec
- Typecheck and tests pass
- Types synced across shared-types and server
- Feature README.md updated if behavior or API changed
- No imports from another feature's internals (only through index.ts)

## API-First Design
- SatMap is an API platform — no mobile app
- Every feature is exposed via REST endpoints
- Analysis jobs are asynchronous (return job ID, poll for results)
- Pipeline verticals are pluggable via the VerticalProfile system
