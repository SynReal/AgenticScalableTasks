import { compositionDigest } from './contracts.mjs';

// Model-selected semantic roles are proposals, not permissions or asset IDs.
// Bind only to components that have passed native source admission.
export function measureConstructionDiversity(roles = [], admission) {
  return roles.map(role => {
    const models = (admission?.components || []).filter(c => {
      const category = c.kind === 'object' ? c.category
        : /^robocasa\/models\/assets\/fixtures\/([^/]+)\//.exec(c.modelPath || '')?.[1];
      return c.kind === role.kind && category === role.category;
    }).flatMap(c => {
      const file = admission.sourceFiles?.find(f => f.path === c.modelPath);
      return file ? [{ instance: c.instance, modelPath: c.modelPath, sha256: file.sha256 }] : [];
    });
    return { ...role, status: models.length ? 'measured_category' : 'not_observed', models };
  });
}

export function diversityAddsCoverage(current, previous) {
  return current.some(role => {
    const seen = new Set(previous.flatMap(m => m.diversityEvidence || [])
      .filter(r => r.role === role.role && r.kind === role.kind && r.category === role.category)
      .flatMap(r => r.models.map(m => m.sha256)));
    return seen.size < 2 && role.models.some(m => !seen.has(m.sha256));
  });
}

export function constructionDiversitySummary(roles = [], members = []) {
  return roles.map(role => {
    const evidence = members.flatMap(m => m.diversityEvidence || []).filter(r =>
      r.role === role.role && r.kind === role.kind && r.category === role.category);
    const models = new Set(evidence.flatMap(r => r.models.map(m => m.sha256)));
    return { ...role, observedModels: models.size,
      status: models.size > 1 ? 'variation_observed' : models.size ? 'single_model_observed' : 'not_observed',
      evidenceDigest: compositionDigest(evidence) };
  });
}
