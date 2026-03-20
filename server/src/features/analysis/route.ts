/**
 * Analysis API — submit and retrieve geospatial analysis jobs.
 *
 * POST /api/analysis/run  — submit an analysis job (async)
 * GET  /api/analysis/:id  — get analysis status and results
 * GET  /api/analysis/:id/geojson — download GeoJSON results
 */

import { Router } from 'express';
import { eq } from 'drizzle-orm';
import { getDb } from '../../shared/db/connection.js';
import { analyses, analysisResults, projects } from '../../shared/db/schema.js';
import { authenticateApiKey } from '../../shared/middleware/auth.js';
import { runPipelineAsync } from './pipeline-runner.js';

const router = Router();

router.use(authenticateApiKey);

// POST /api/analysis/run — submit an analysis job
router.post('/run', async (req, res) => {
  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const { projectId, centerLat, centerLon, params } = req.body;

  if (!projectId || centerLat == null || centerLon == null) {
    res.status(400).json({
      error: 'projectId, centerLat, and centerLon are required',
    });
    return;
  }

  // Look up the project to get its vertical
  const [project] = await db
    .select()
    .from(projects)
    .where(eq(projects.id, projectId))
    .limit(1);

  if (!project) {
    res.status(404).json({ error: 'Project not found' });
    return;
  }

  // Create analysis record
  const [analysis] = await db
    .insert(analyses)
    .values({
      projectId,
      vertical: project.vertical,
      status: 'queued',
      inputParams: {
        centerLat,
        centerLon,
        ...params,
      },
      imagerySource: 'naip',
      bbox: null,
    })
    .returning();

  // Kick off pipeline asynchronously
  runPipelineAsync(analysis.id, project.vertical, centerLat, centerLon);

  res.status(202).json({
    analysisId: analysis.id,
    status: 'queued',
    message: 'Analysis job submitted. Poll GET /api/analysis/:id for status.',
  });
});

// GET /api/analysis/:id — get analysis status
router.get('/:id', async (req, res) => {
  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const [analysis] = await db
    .select()
    .from(analyses)
    .where(eq(analyses.id, req.params.id))
    .limit(1);

  if (!analysis) {
    res.status(404).json({ error: 'Analysis not found' });
    return;
  }

  // If completed, include results
  let results = null;
  if (analysis.status === 'completed') {
    results = await db
      .select()
      .from(analysisResults)
      .where(eq(analysisResults.analysisId, analysis.id));
  }

  res.json({
    ...analysis,
    results: results ?? undefined,
  });
});

// GET /api/analysis/:id/geojson — download combined GeoJSON
router.get('/:id/geojson', async (req, res) => {
  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const [analysis] = await db
    .select()
    .from(analyses)
    .where(eq(analyses.id, req.params.id))
    .limit(1);

  if (!analysis) {
    res.status(404).json({ error: 'Analysis not found' });
    return;
  }

  if (analysis.status !== 'completed') {
    res.status(409).json({
      error: `Analysis is ${analysis.status}, not completed`,
    });
    return;
  }

  const results = await db
    .select()
    .from(analysisResults)
    .where(eq(analysisResults.analysisId, analysis.id));

  // Combine all layers into a single GeoJSON response
  const combined: Record<string, unknown> = {
    metadata: {
      analysisId: analysis.id,
      vertical: analysis.vertical,
      completedAt: analysis.completedAt,
    },
  };

  for (const result of results) {
    combined[result.layerName] = result.geojson;
  }

  res.json(combined);
});

export default router;
