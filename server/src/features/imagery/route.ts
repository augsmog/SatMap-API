/**
 * Imagery API — search available satellite imagery and get previews.
 */

import { Router } from 'express';

const router = Router();

const NAIP_STAC_URL = 'https://planetarycomputer.microsoft.com/api/stac/v1';

// GET /api/imagery/search — search available imagery for a location
router.get('/search', async (req, res) => {
  const { lat, lon, source } = req.query;

  if (!lat || !lon) {
    res.status(400).json({ error: 'lat and lon query params are required' });
    return;
  }

  const centerLat = parseFloat(lat as string);
  const centerLon = parseFloat(lon as string);
  const imagerySource = (source as string) || 'naip';

  const collection = imagerySource === 'sentinel2' ? 'sentinel-2-l2a' : 'naip';

  try {
    const searchUrl = `${NAIP_STAC_URL}/search`;
    const resp = await fetch(searchUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        collections: [collection],
        bbox: [centerLon - 0.01, centerLat - 0.01, centerLon + 0.01, centerLat + 0.01],
        limit: 5,
        sortby: [{ field: 'datetime', direction: 'desc' }],
      }),
    });

    const data = await resp.json();
    const items = (data as any).features?.map((f: any) => ({
      id: f.id,
      datetime: f.properties?.datetime,
      cloudCover: f.properties?.['eo:cloud_cover'],
      collection: f.collection,
    })) ?? [];

    res.json({ source: imagerySource, items });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(502).json({ error: `STAC search failed: ${message}` });
  }
});

// GET /api/imagery/preview — get a Mapbox satellite preview URL
router.get('/preview', (req, res) => {
  const { lat, lon, zoom } = req.query;

  if (!lat || !lon) {
    res.status(400).json({ error: 'lat and lon query params are required' });
    return;
  }

  const mapboxToken = process.env.MAPBOX_ACCESS_TOKEN;
  if (!mapboxToken) {
    res.status(503).json({ error: 'MAPBOX_ACCESS_TOKEN not configured' });
    return;
  }

  const z = parseInt((zoom as string) || '17', 10);
  const previewUrl =
    `https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/` +
    `${lon},${lat},${z},0/600x400@2x?access_token=${mapboxToken}`;

  res.json({ previewUrl });
});

export default router;
