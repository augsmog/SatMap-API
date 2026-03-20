/**
 * API key authentication middleware.
 *
 * Validates the x-api-key header against hashed keys in the database.
 * For development, SATMAP_API_MASTER_KEY bypasses validation.
 */

import { createHash } from 'node:crypto';
import type { Request, Response, NextFunction } from 'express';
import { eq } from 'drizzle-orm';
import { getDb } from '../db/connection.js';
import { apiKeys } from '../db/schema.js';

export function hashApiKey(key: string): string {
  return createHash('sha256').update(key).digest('hex');
}

export async function authenticateApiKey(
  req: Request,
  res: Response,
  next: NextFunction,
): Promise<void> {
  const key = req.headers['x-api-key'] as string | undefined;

  if (!key) {
    res.status(401).json({ error: 'Missing x-api-key header' });
    return;
  }

  // Master key bypass for development
  const masterKey = process.env.SATMAP_API_MASTER_KEY;
  if (masterKey && key === masterKey) {
    (req as any).apiKeyId = 'master';
    (req as any).apiKeyTier = 'enterprise';
    next();
    return;
  }

  const db = getDb();
  if (!db) {
    res.status(503).json({ error: 'Database not configured' });
    return;
  }

  const keyHash = hashApiKey(key);
  const [record] = await db
    .select()
    .from(apiKeys)
    .where(eq(apiKeys.keyHash, keyHash))
    .limit(1);

  if (!record) {
    res.status(401).json({ error: 'Invalid API key' });
    return;
  }

  if (record.expiresAt && new Date(record.expiresAt) < new Date()) {
    res.status(401).json({ error: 'API key expired' });
    return;
  }

  (req as any).apiKeyId = record.id;
  (req as any).apiKeyTier = record.tier;
  next();
}
