import assert from "node:assert/strict";
import test from "node:test";
import { UX_EN } from "../src/ux-translations.mjs";
import { EN, PARAMETER_EN } from "../src/english-catalog.mjs";
import { listCommands } from "../server/command-registry.mjs";

test("English task forms cover the server-provided field names, options and help", () => {
  for (const command of listCommands()) {
    for (const field of command.parameters) {
      const texts = [PARAMETER_EN[field.id] ?? field.label, field.placeholder, field.help,
        ...(field.options ?? []).map(option => option.label)];
      for (const text of texts.filter(Boolean)) {
        assert.doesNotMatch(EN[text] ?? text, /\p{Script=Han}/u, `${command.id}.${field.id} — ${text}`);
      }
    }
  }
});

test("UX translations preserve filenames, counts, ranges and version placeholders", () => {
  const placeholders = value => [...value.matchAll(/\{([A-Za-z][A-Za-z0-9_]*)\}/g)].map(match => match[1]).sort();
  for (const [chinese, english] of Object.entries(UX_EN)) {
    assert.equal(typeof english, "string", chinese);
    assert.ok(english.length > 0, chinese);
    assert.deepEqual(placeholders(english), placeholders(chinese), chinese);
    assert.equal(/[\u4e00-\u9fff]/u.test(english), false, chinese);
  }
});
