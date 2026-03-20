/**
 * Vertical configuration types for the SatMap platform.
 */

export interface VerticalConfig {
  name: string;
  displayName: string;
  description: string;
  classes: string[];
  imagerySources: string[];
  status: 'active' | 'beta' | 'planned';
}
