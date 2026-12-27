import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
// Load the optional English catalog on demand without remounting the
// workstation or discarding open dialogs, terminal tabs or unsaved edits.
let english;

const STORAGE_KEY = "dfl-webui-language";
const supportedLanguages = new Set(["zh", "en"]);

function interpolate(template, values) {
  if (!values) return template;
  return template.replace(/\{(\w+)\}/g, (match, key) => (
    Object.hasOwn(values, key) ? String(values[key]) : match
  ));
}

export function translateText(text, language = "zh", values) {
  if (typeof text !== "string") return text;
  if (language==="en" && !values) {
    const match=text.match(/^DST 第 (\d+)、(\d+) 段的原帧或时间戳冲突，请调整分段$/);
    if (match) return translateText("DST 第 {a}、{b} 段的原帧或时间戳冲突，请调整分段",language,{a:match[1],b:match[2]});
  }
  const template = language === "en" ? english?.EN[text] ?? text : text;
  return interpolate(template, values);
}

function titleCaseModel(value) {
  const map = { me: "ME" };
  return map[value] ?? value.toUpperCase();
}

function generatedCommandEnglish(command) {
  const [prefix, suffix] = command.id.split(".");
  if (prefix === "train") {
    const model = titleCaseModel(suffix);
    return [`Train ${model}`, model, `Train ${model} with current DFL; complete CLI prompts remain in the Web terminal.`];
  }
  if (prefix === "merge") {
    const model = titleCaseModel(suffix);
    return [`Merge ${model} faces`, `${model} merge`, `Use the ${model} model to generate merged and merged_mask image sequences.`];
  }
  if (prefix === "export" && suffix.startsWith("dfm_")) {
    const model = titleCaseModel(suffix.slice(4));
    return [`Export ${model} DFM`, `${model} DFM`, `Export the ${model} model as a DeepFaceLive-compatible DFM.`];
  }
  const dataset = command.id.match(/^(src|dst)\.(.+)$/);
  if (dataset) {
    const side = dataset[1].toUpperCase();
    const action = {
      landmarks_debug: ["Generate landmarks debug images", "Debug images"],
      faces_resize: ["Resize aligned faces", "Resize"],
      faces_enhance: ["Enhance aligned faces", "Enhance"],
      faces_pack: ["Pack aligned faces", "Pack"],
      faces_unpack: ["Unpack aligned faces", "Unpack"],
      recover_names: ["Recover original filenames", "Recover names"],
      metadata_save: ["Save faceset metadata", "Save metadata"],
      metadata_restore: ["Restore faceset metadata", "Restore metadata"],
      recover_batch: ["Recover a sort or metadata batch", "Recover batch"],
    }[dataset[2]];
    if (action) {
      return [`${action[0]} · ${side}`, `${side} ${action[1]}`, translateText(command.description, "en")];
    }
  }
  const xseg = command.id.match(/^xseg\.(src|dst)_(apply_builtin|remove_labels|remove_mask|fetch_labels)$/);
  if (xseg) {
    const side = xseg[1].toUpperCase();
    const action = {
      apply_builtin: ["Apply built-in XSeg", "Built-in mask"],
      remove_labels: ["Remove drawn labels", "Remove labels"],
      remove_mask: ["Remove applied mask", "Remove mask"],
      fetch_labels: ["Fetch labeled faces", "Fetch labels"],
    }[xseg[2]];
    return [`${action[0]} · ${side}`, `${side} ${action[1]}`, translateText(command.description, "en")];
  }
  return null;
}

export function localizeCommand(command, language) {
  if (!command || language !== "en") return command;
  const metadata = english?.COMMAND_EN[command.id] ?? generatedCommandEnglish(command);
  return {
    ...command,
    label: metadata?.[0] ?? command.label,
    shortLabel: metadata?.[1] ?? command.shortLabel,
    description: metadata?.[2] ?? command.description,
    parameters: (command.parameters ?? []).map((schema) => ({
      ...schema,
      label: english?.PARAMETER_EN[schema.id] ?? translateText(schema.label, "en"),
      placeholder: translateText(schema.placeholder, "en"),
      help: translateText(schema.help, "en"),
      options: schema.options?.map((option) => ({
        ...option,
        label: translateText(option.label, "en")
          .replace("（推荐）", " (recommended)")
          .replace("（更省空间）", " (smaller)")
          .replace("（快速测试）", " (quick test)")
          .replace("（恢复原顺序）", " (restore original order)")
          .replace("（DFL 原生）", " (DFL native)")
          .replace("组合", " combination"),
      })),
    })),
  };
}

function readInitialLanguage() {
  if (typeof window === "undefined") return "zh";
  const queryLanguage = new URLSearchParams(window.location.search).get("lang")?.toLowerCase();
  if (supportedLanguages.has(queryLanguage)) return queryLanguage;
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (supportedLanguages.has(saved)) return saved;
  } catch { /* A disabled storage area must not prevent startup. */ }
  return "zh";
}

export const I18nContext = createContext({
  language: "zh",
  setLanguage: () => {},
  t: (key, values) => translateText(key, "zh", values),
  localizeCommand: (command) => command,
});

export function LanguageProvider({ children }) {
  const [requested, setRequested] = useState(readInitialLanguage);
  const [loaded, setLoaded] = useState(Boolean(english));
  const [failed, setFailed] = useState(false);
  const language = requested === "en" && loaded ? "en" : "zh";
  const setLanguage = useCallback(next => {
    if (!supportedLanguages.has(next)) return;
    setFailed(false);
    setRequested(next);
  }, []);

  useEffect(() => {
    if (requested !== "en" || loaded) return;
    let current = true;
    import("./english-catalog.mjs").then(catalog => {
      if (!current) return;
      english = catalog;
      setLoaded(true);
    }).catch(() => {
      if (current) { setRequested("zh"); setFailed(true); }
    });
    return () => { current = false; };
  }, [requested, loaded]);

  useEffect(() => {
    if (requested !== language || failed) return;
    try { window.localStorage.setItem(STORAGE_KEY, language); }
    catch { /* The URL still records the current choice. */ }
    document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
    document.title = language === "zh" ? "DFL-PT-WEBUI 管理台" : "DFL-PT-WEBUI Console";
    const url = new URL(window.location.href);
    if (url.searchParams.get("lang") !== language) {
      url.searchParams.set("lang", language);
      window.history.replaceState(null, "", url);
    }
  }, [language, requested, failed]);

  const value = useMemo(() => ({
    language,
    setLanguage,
    t: (key, values) => translateText(key, language, values),
    localizeCommand: (command) => localizeCommand(command, language),
  }), [language, setLanguage]);

  return <I18nContext.Provider value={value}>
    {failed && <div role="alert">英文资源加载失败，请重试。 English unavailable. Select EN to retry.</div>}
    {children}
  </I18nContext.Provider>;
}

export function useI18n() {
  return useContext(I18nContext);
}
