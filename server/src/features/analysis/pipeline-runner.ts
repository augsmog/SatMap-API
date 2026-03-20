/**
 * Pipeline runner — spawns the Python pipeline as a subprocess.
 *
 * Runs asynchronously and updates the analysis record on completion.
 */

import { spawn } from 'node:child_process';
import { resolve } from 'node:path';
import { eq } from 'drizzle-orm';
import { getDb } from '../../shared/db/connection.js';
import { analyses } from '../../shared/db/schema.js';

const PIPELINE_DIR = resolve(import.meta.dirname, '../../../../pipeline');

/**
 * Run the pipeline asynchronously for a given analysis.
 * Updates the analysis status in the database on completion/failure.
 */
export function runPipelineAsync(
  analysisId: string,
  vertical: string,
  centerLat: number,
  centerLon: number,
): void {
  // Fire and forget — updates DB on completion
  runPipeline(analysisId, vertical, centerLat, centerLon).catch((err) => {
    console.error(`[pipeline] Error for analysis ${analysisId}:`, err);
  });
}

async function runPipeline(
  analysisId: string,
  vertical: string,
  centerLat: number,
  centerLon: number,
): Promise<void> {
  const db = getDb();
  if (!db) {
    console.error('[pipeline] No database connection');
    return;
  }

  // Mark as processing
  await db
    .update(analyses)
    .set({ status: 'processing', startedAt: new Date() })
    .where(eq(analyses.id, analysisId));

  try {
    const exitCode = await spawnPipeline(vertical, centerLat, centerLon);

    if (exitCode === 0) {
      await db
        .update(analyses)
        .set({ status: 'completed', completedAt: new Date() })
        .where(eq(analyses.id, analysisId));
    } else {
      await db
        .update(analyses)
        .set({
          status: 'failed',
          errorMessage: `Pipeline exited with code ${exitCode}`,
          completedAt: new Date(),
        })
        .where(eq(analyses.id, analysisId));
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    await db
      .update(analyses)
      .set({
        status: 'failed',
        errorMessage: message,
        completedAt: new Date(),
      })
      .where(eq(analyses.id, analysisId));
  }
}

function spawnPipeline(
  vertical: string,
  centerLat: number,
  centerLon: number,
): Promise<number> {
  return new Promise((resolve, reject) => {
    const args = [
      'run_pipeline.py',
      '--vertical', vertical,
      '--skip-fetch', // TODO: implement single-item fetch
      '--skip-segment',
    ];

    console.log(
      `[pipeline] Starting: python ${args.join(' ')} ` +
      `(lat=${centerLat}, lon=${centerLon})`,
    );

    const proc = spawn('python3', args, {
      cwd: PIPELINE_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    let stdout = '';
    let stderr = '';

    proc.stdout.on('data', (data: Buffer) => {
      stdout += data.toString();
    });

    proc.stderr.on('data', (data: Buffer) => {
      stderr += data.toString();
    });

    proc.on('close', (code) => {
      if (stdout) console.log(`[pipeline] stdout: ${stdout.slice(0, 500)}`);
      if (stderr) console.error(`[pipeline] stderr: ${stderr.slice(0, 500)}`);
      resolve(code ?? 1);
    });

    proc.on('error', (err) => {
      reject(err);
    });
  });
}
