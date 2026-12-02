// Strict evaluator for the explicit JSON Schema keyword subset used by schemas.mjs.
// No defaults, coercion, field deletion, external refs or executable expressions.
export function validateSchema(schema, input) {
  const errors = [];
  let visits = 0;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  function visit(rule, value, path, output, depth = 0) {
    if (++visits > 100000 || depth > 80) throw new Error('Composition document exceeds validation limits.');
    const fail = (message) => output.push({ code: 'SCHEMA', path, message });
    if (rule.$ref) {
      const target = schema.$defs[rule.$ref.replace('#/$defs/', '')];
      if (!target) throw new Error(`Unknown internal schema reference: ${rule.$ref}`);
      visit(target, value, path, output, depth + 1); return;
    }
    if (rule.anyOf) {
      const branches = rule.anyOf.map((branch) => { const issues = []; visit(branch, value, path, issues, depth + 1); return issues; });
      if (branches.every((branch) => branch.length)) fail('Does not match any permitted shape.');
      return;
    }
    if (Object.hasOwn(rule, 'const') && !same(rule.const, value)) fail(`Expected ${JSON.stringify(rule.const)}.`);
    if (rule.enum && !rule.enum.some((allowed) => same(allowed, value))) fail('Unsupported enum value.');
    const type = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
    if (rule.type && (rule.type === 'integer' ? !Number.isSafeInteger(value) : type !== rule.type)) {
      fail(`Expected ${rule.type}.`); return;
    }
    if (type === 'number') {
      if (!Number.isFinite(value)) fail('Expected a finite number.');
      if (rule.minimum !== undefined && value < rule.minimum) fail('Below minimum.');
      if (rule.exclusiveMinimum !== undefined && value <= rule.exclusiveMinimum) fail('Below exclusive minimum.');
      if (rule.maximum !== undefined && value > rule.maximum) fail('Above maximum.');
    }
    if (type === 'string') {
      const length = [...value].length;
      if (rule.minLength !== undefined && length < rule.minLength) fail('String too short.');
      if (rule.maxLength !== undefined && length > rule.maxLength) fail('String too long.');
      if (rule.pattern && !new RegExp(rule.pattern).test(value)) fail('Invalid string format.');
    }
    if (type === 'array') {
      if (value.length < (rule.minItems ?? 0) || value.length > (rule.maxItems ?? Infinity)) fail('Invalid array length.');
      if (rule.items) value.forEach((item, index) => visit(rule.items, item, `${path}/${index}`, output, depth + 1));
    }
    if (type === 'object') {
      if (![Object.prototype, null].includes(Object.getPrototypeOf(value))) { fail('Expected plain JSON object.'); return; }
      for (const key of rule.required || []) if (!Object.hasOwn(value, key)) output.push({ code: 'SCHEMA', path: `${path}/${key}`, message: 'Required field missing.' });
      for (const [key, item] of Object.entries(value)) {
        if (!Object.hasOwn(rule.properties || {}, key)) {
          if (rule.additionalProperties === false) output.push({ code: 'UNKNOWN_FIELD', path: `${path}/${key}`, message: 'Unsupported field; refusing to discard it.' });
        } else visit(rule.properties[key], item, `${path}/${key}`, output, depth + 1);
      }
    }
  }
  visit(schema, input, '', errors);
  return { valid: errors.length === 0, errors };
}
