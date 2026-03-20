/**
 * Verticals API — list available analysis verticals.
 */

import { Router } from 'express';

const router = Router();

const VERTICALS = [
  {
    name: 'golf',
    displayName: 'Golf Course Mapping',
    description: 'Segment fairways, greens, bunkers, water, and tee boxes',
    classes: ['background', 'fairway', 'green', 'bunker', 'water', 'tee_box', 'rough'],
    imagerySources: ['naip'],
    status: 'active',
  },
  {
    name: 'pool_detection',
    displayName: 'Pool & Structure Detection',
    description: 'Detect swimming pools, buildings, and accessory structures for tax assessment',
    classes: ['background', 'pool', 'building', 'patio_deck', 'vegetation'],
    imagerySources: ['naip'],
    status: 'active',
  },
  {
    name: 'agriculture',
    displayName: 'Agriculture / Precision Farming',
    description: 'Detect field boundaries, crop health, and farm infrastructure',
    classes: ['background', 'field', 'field_boundary', 'water', 'building', 'tree_line'],
    imagerySources: ['naip', 'sentinel2'],
    status: 'active',
  },
];

// GET /api/verticals — list all available verticals
router.get('/', (_req, res) => {
  res.json({ verticals: VERTICALS });
});

// GET /api/verticals/:name — get vertical details
router.get('/:name', (req, res) => {
  const vertical = VERTICALS.find((v) => v.name === req.params.name);
  if (!vertical) {
    res.status(404).json({ error: `Vertical '${req.params.name}' not found` });
    return;
  }
  res.json(vertical);
});

export default router;
