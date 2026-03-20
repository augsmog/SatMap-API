/**
 * SatMap API Database Schema — Drizzle ORM for Supabase (PostgreSQL + PostGIS).
 *
 * Tables: api_keys, projects, analyses, analysis_results, analysis_metrics
 */

import {
  pgTable,
  uuid,
  text,
  integer,
  real,
  timestamp,
  jsonb,
  index,
  uniqueIndex,
} from 'drizzle-orm/pg-core';

// ─── API Keys ────────────────────────────────────────────────────────

export const apiKeys = pgTable('api_keys', {
  id: uuid('id').primaryKey().defaultRandom(),
  keyHash: text('key_hash').notNull(),
  name: text('name').notNull(),
  ownerEmail: text('owner_email').notNull(),
  tier: text('tier').notNull().default('free'), // free | pro | enterprise
  rateLimitPerHour: integer('rate_limit_per_hour').notNull().default(100),
  createdAt: timestamp('created_at').notNull().defaultNow(),
  expiresAt: timestamp('expires_at'),
}, (table) => [
  uniqueIndex('api_keys_hash_idx').on(table.keyHash),
  index('api_keys_email_idx').on(table.ownerEmail),
]);

// ─── Projects ────────────────────────────────────────────────────────

export const projects = pgTable('projects', {
  id: uuid('id').primaryKey().defaultRandom(),
  apiKeyId: uuid('api_key_id').notNull().references(() => apiKeys.id),
  name: text('name').notNull(),
  vertical: text('vertical').notNull(), // golf, pool_detection, agriculture, etc.
  aoiGeojson: jsonb('aoi_geojson'), // GeoJSON Polygon for area of interest
  metadata: jsonb('metadata').default('{}'),
  createdAt: timestamp('created_at').notNull().defaultNow(),
  updatedAt: timestamp('updated_at').notNull().defaultNow(),
}, (table) => [
  index('projects_api_key_idx').on(table.apiKeyId),
  index('projects_vertical_idx').on(table.vertical),
]);

// ─── Analyses ────────────────────────────────────────────────────────

export const analyses = pgTable('analyses', {
  id: uuid('id').primaryKey().defaultRandom(),
  projectId: uuid('project_id').notNull().references(() => projects.id, { onDelete: 'cascade' }),
  vertical: text('vertical').notNull(),
  status: text('status').notNull().default('queued'), // queued | processing | completed | failed
  inputParams: jsonb('input_params').default('{}'),
  imagerySource: text('imagery_source').default('naip'),
  imageryDate: text('imagery_date'),
  bbox: jsonb('bbox'), // [west, south, east, north]
  startedAt: timestamp('started_at'),
  completedAt: timestamp('completed_at'),
  errorMessage: text('error_message'),
  createdAt: timestamp('created_at').notNull().defaultNow(),
}, (table) => [
  index('analyses_project_idx').on(table.projectId),
  index('analyses_status_idx').on(table.status),
  index('analyses_vertical_idx').on(table.vertical),
]);

// ─── Analysis Results ────────────────────────────────────────────────

export const analysisResults = pgTable('analysis_results', {
  id: uuid('id').primaryKey().defaultRandom(),
  analysisId: uuid('analysis_id').notNull().references(() => analyses.id, { onDelete: 'cascade' }),
  layerName: text('layer_name').notNull(), // e.g., "pools", "fields", "buildings"
  featureCount: integer('feature_count').notNull().default(0),
  geojson: jsonb('geojson').notNull(), // GeoJSON FeatureCollection
  meanConfidence: real('mean_confidence'),
  metadata: jsonb('metadata').default('{}'),
  createdAt: timestamp('created_at').notNull().defaultNow(),
}, (table) => [
  index('analysis_results_analysis_idx').on(table.analysisId),
]);

// ─── Analysis Metrics ────────────────────────────────────────────────

export const analysisMetrics = pgTable('analysis_metrics', {
  id: uuid('id').primaryKey().defaultRandom(),
  analysisId: uuid('analysis_id').notNull().references(() => analyses.id, { onDelete: 'cascade' }),
  meanIou: real('mean_iou'),
  perClassIou: jsonb('per_class_iou'), // { class_name: iou_value }
  pixelAccuracy: real('pixel_accuracy'),
  processingTimeS: real('processing_time_s'),
  tileCount: integer('tile_count'),
  createdAt: timestamp('created_at').notNull().defaultNow(),
}, (table) => [
  uniqueIndex('analysis_metrics_analysis_idx').on(table.analysisId),
]);
