import { compositionDigest } from './contracts.mjs';
import { compositionCatalogError as fail } from './catalogDescriptions.mjs';

export function constructionAssetVocabulary(snapshot) {
  const groups = new Map();
  for (const item of snapshot?.objects || []) {
    const fixture = /^robocasa\/models\/assets\/fixtures\/([^/]+)\//.exec(item.sourcePath);
    const object = /^robocasa\/models\/assets\/objects\/[^/]+\/([^/]+)\//.exec(item.sourcePath);
    if (!fixture && !object) continue;
    const kind = fixture ? 'fixture' : 'object', category = (fixture || object)[1], key = `${kind}:${category}`;
    if (!groups.has(key)) groups.set(key, { kind, category, sourceModels: new Set() });
    groups.get(key).sourceModels.add(item.sourcePath);
  }
  return [...groups.values()].map(({ sourceModels, ...group }) => ({ ...group, declaredModels: sourceModels.size }))
    .sort((a, b) => `${a.kind}:${a.category}`.localeCompare(`${b.kind}:${b.category}`));
}

// Compare the official task's measured target, never a random scene distractor
// or a model-provided asset identity. Different layout/style alone is irrelevant.
export function evaluateConstructionTargets({ constraints = [], measured, admission, previous = [] }) {
  if (!constraints.length) return [];
  if (measured?.schemaVersion !== 'robocasa-construction-targets/1' || !Array.isArray(measured.targets))
    throw fail(422, 'CONSTRUCTION_TARGET_UNRESOLVED', '无法从官方任务定义确定实际目标资产。');
  return constraints.map(constraint => {
    if (!['all_distinct', 'all_same'].includes(constraint.relation))
      throw fail(422, 'CONSTRUCTION_TARGET_PLAN_INVALID', '不支持的目标资产关系。');
    const candidates = measured.targets.filter(t => t.kind === constraint.kind
      && (t.category === constraint.category || constraint.kind === 'object' && constraint.category === '*'));
    const byInstance = new Map(candidates.map(t => [t.instance, t]));
    if (byInstance.size !== 1) throw fail(422, 'CONSTRUCTION_TARGET_UNRESOLVED', '官方任务中匹配的目标不唯一或缺少资产身份。');
    const target = [...byInstance.values()][0];
    const component = admission.components.find(c => c.kind === target.kind && c.instance === target.instance);
    const file = admission.sourceFiles.find(f => f.path === target.modelPath);
    const match = target.kind === 'fixture' ? /^robocasa\/models\/assets\/fixtures\/([^/]+)\//.exec(target.modelPath)
      : /^robocasa\/models\/assets\/objects\/[^/]+\/([^/]+)\//.exec(target.modelPath);
    if (!component || component.modelPath !== target.modelPath || match?.[1] !== target.category
      || !file || file.sha256 !== target.sourceSha256 || !target.bindings?.length
      || target.bindings.some(b => !['success_fixture_attribute', 'success_object_name'].includes(b.kind)))
      throw fail(422, 'CONSTRUCTION_TARGET_UNBOUND', '实际目标未绑定到已核验的 RoboCasa 资产。');
    const prior = previous.flatMap(member => member.targetChecks || []).filter(c => c.constraintId === constraint.id);
    if (constraint.relation === 'all_distinct' && prior.some(c => c.target.modelPath === target.modelPath || c.target.sourceSha256 === target.sourceSha256))
      throw fail(422, 'CONSTRUCTION_TARGET_REPEAT', '候选使用了已选过的目标模型，将更换候选。');
    if (constraint.relation === 'all_same' && prior.some(c => c.target.modelPath !== target.modelPath || c.target.sourceSha256 !== target.sourceSha256))
      throw fail(422, 'CONSTRUCTION_TARGET_MISMATCH', '候选目标与要求保留的模型不同，将更换候选。');
    const body = { constraintId: constraint.id, sourceQuote: constraint.quote, relation: constraint.relation,
      status: 'satisfied', target, evidenceDigest: compositionDigest(measured) };
    return { ...body, digest: compositionDigest(body) };
  });
}
