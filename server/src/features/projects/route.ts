/**
 * Projects API — CRUD for geospatial analysis projects.
 *
 * A project groups related analyses under a single vertical.
 */

import { Router } from 'express';
import { eq } from 'drizzle-orm';
import { getDb } from '../../shared/db/connection.js';
import { projects } from '../../shared/db/schema.js';
import { authenticateApiKey } from '../../shared/middleware/auth.js';

const router = Router();

// All project routes require authentication
router.use(authenticateApiKey);

// POST /api/projects — create a new project
router.post('/', async (req, res) => {
  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const { name, vertical, aoiGeojson, metadata } = req.body;
  if (!name || !vertical) {
    res.status(400).json({ error: 'name and vertical are required' });
    return;
  }

  const apiKeyId = (req as any).apiKeyId;

  const [project] = await db
    .insert(projects)
    .values({
      apiKeyId: apiKeyId === 'master' ? '00000000-0000-0000-0000-000000000000' : apiKeyId,
      name,
      vertical,
      aoiGeojson: aoiGeojson ?? null,
      metadata: metadata ?? {},
    })
    .returning();

  res.status(201).json(project);
});

// GET /api/projects — list projects
router.get('/', async (req, res) => {
  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const apiKeyId = (req as any).apiKeyId;
  let results;

  if (apiKeyId === 'master') {
    results = await db.select().from(projects).limit(100);
  } else {
    results = await db
      .select()
      .from(projects)
      .where(eq(projects.apiKeyId, apiKeyId))
      .limit(100);
  }

  res.json({ projects: results });
});

// GET /api/projects/:id — get project details
router.get('/:id', async (req, res) => {
  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const [project] = await db
    .select()
    .from(projects)
    .where(eq(projects.id, req.params.id))
    .limit(1);

  if (!project) {
    res.status(404).json({ error: 'Project not found' });
    return;
  }

  res.json(project);
});

// DELETE /api/projects/:id — delete project
router.delete('/:id', async (req, res) => {
  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const [deleted] = await db
    .delete(projects)
    .where(eq(projects.id, req.params.id))
    .returning();

  if (!deleted) {
    res.status(404).json({ error: 'Project not found' });
    return;
  }

  res.json({ deleted: true, id: deleted.id });
});

export default router;
