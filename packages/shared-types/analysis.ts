/**
 * Analysis types for the SatMap platform.
 */

import type { GeoJSONFeatureCollection, BBox } from './geojson.js';
import type { VerticalName } from './project.js';

export type AnalysisStatus = 'queued' | 'processing' | 'completed' | 'failed';

export interface Analysis {
  id: string;
  projectId: string;
  vertical: VerticalName;
  status: AnalysisStatus;
  inputParams: Record<string, unknown>;
  imagerySource: string;
  imageryDate: string | null;
  bbox: BBox | null;
  startedAt: string | null;
  completedAt: string | null;
  errorMessage: string | null;
  createdAt: string;
}

export interface AnalysisResult {
  id: string;
  analysisId: string;
  layerName: string;
  featureCount: number;
  geojson: GeoJSONFeatureCollection;
  meanConfidence: number | null;
  metadata: Record<string, unknown>;
}

export interface AnalysisMetrics {
  id: string;
  analysisId: string;
  meanIou: number | null;
  perClassIou: Record<string, number> | null;
  pixelAccuracy: number | null;
  processingTimeS: number | null;
  tileCount: number | null;
}

export interface RunAnalysisRequest {
  projectId: string;
  centerLat: number;
  centerLon: number;
  params?: Record<string, unknown>;
}

export interface RunAnalysisResponse {
  analysisId: string;
  status: 'queued';
  message: string;
}
