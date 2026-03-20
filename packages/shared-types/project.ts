/**
 * Project types for the SatMap platform.
 */

import type { GeoJSONPolygon } from './geojson.js';

export type VerticalName =
  | 'golf'
  | 'pool_detection'
  | 'agriculture'
  | 'insurance'
  | 'real_estate'
  | 'telecom'
  | 'solar'
  | 'construction'
  | 'carbon'
  | 'disaster'
  | 'av_hd_maps';

export interface Project {
  id: string;
  apiKeyId: string;
  name: string;
  vertical: VerticalName;
  aoiGeojson: GeoJSONPolygon | null;
  metadata: Record<string, unknown>;
  createdAt: string;
  updatedAt: string;
}

export interface CreateProjectRequest {
  name: string;
  vertical: VerticalName;
  aoiGeojson?: GeoJSONPolygon;
  metadata?: Record<string, unknown>;
}
