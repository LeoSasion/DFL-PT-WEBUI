// A tab-local safety copy. Never store images, applied masks or the undo stack.
const prefix = "dfl.xseg.v1.";
const maxLength = 384 * 1024;
const maxDrafts = 48;
const validType = type => type === "include" || type === "exclude";
const dimension = size => Number.isSafeInteger(size) && size > 0;
const hash = revision => typeof revision === "string" && /^[a-f0-9]{64}$/.test(revision);

export function draftKey(projectId, side, name) {
  if (!projectId || !["src","dst"].includes(side) || !name) return null;
  return prefix + JSON.stringify([projectId,side,name]);
}

export function draftKeys() {
  try { return new Set(Object.keys(sessionStorage).filter(key => key.startsWith(prefix))); }
  catch { return new Set(); }
}

function valid(row, key) {
  if (!row || row.version !== 1 || draftKey(row.projectId, row.side, row.name) !== key
      || !hash(row.revision) || !dimension(row.width) || !dimension(row.height)
      || !Array.isArray(row.polygons) || row.polygons.length > 128 || !validType(row.polygonType)) return false;
  let total = 0;
  const points = (values, min = 0) => Array.isArray(values) && values.length >= min
    && (total += values.length) <= 8192 && values.every(pair => Array.isArray(pair)
      && pair.length === 2 && pair.every(Number.isFinite)
      && pair[0] >= 0 && pair[0] <= row.width && pair[1] >= 0 && pair[1] <= row.height);
  return points(row.draft) && row.polygons.every(p => validType(p?.type) && points(p.points,3));
}

export function readDraft(key, annotation) {
  if (!key || !hash(annotation?.revision)) return { unavailable:true };
  let raw;
  try { raw = sessionStorage.getItem(key); }
  catch { return { unavailable:true }; }
  if (raw === null) return { raw };
  let row;
  try { if (raw.length <= maxLength) row = JSON.parse(raw); } catch { /* Never overwrite an unreadable draft. */ }
  if (!valid(row,key)) return { raw, review:{ invalid:true } };
  const conflict = row.revision !== annotation.revision || row.width !== annotation.width || row.height !== annotation.height;
  return { raw, review:{ row, conflict } };
}

export function updateDraft(key, previous, row) {
  if (!key || previous === undefined || sessionStorage.getItem(key) !== previous)
    throw new Error("Draft unavailable or changed");
  if (!row) {
    sessionStorage.removeItem(key);
    return null;
  }
  const raw = JSON.stringify(row);
  if (raw.length > maxLength || !valid(row,key) || (previous === null && draftKeys().size >= maxDrafts))
    throw new Error("Draft exceeds tab capacity or contains invalid points");
  sessionStorage.setItem(key, raw);
  return raw;
}
