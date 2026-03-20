import cors from 'cors';
import express from 'express';
import helmet from 'helmet';
import { projectsRouter } from './features/projects/index.js';
import { analysisRouter } from './features/analysis/index.js';
import { imageryRouter } from './features/imagery/index.js';
import { verticalsRouter } from './features/verticals/index.js';

const app = express();
const PORT = process.env.PORT || 3001;

app.use(helmet({ crossOriginResourcePolicy: { policy: 'cross-origin' } }));
app.use(cors());
app.use(express.json({ limit: '1mb' }));

// Health check
app.get('/health', (_req, res) => {
  res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

// API routes
app.use('/api/projects', projectsRouter);
app.use('/api/analysis', analysisRouter);
app.use('/api/imagery', imageryRouter);
app.use('/api/verticals', verticalsRouter);

app.listen(PORT, () => {
  console.log(`SatMap API server running on port ${PORT}`);
});

export default app;
