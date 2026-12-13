import { useEffect, useRef, useState } from "react";
import { IconArrowRight, IconCommand, IconSearch, IconTool, IconX } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { searchTools } from "../domain/tool-search.js";
import { useDialogFocus } from "./Overlays.jsx";

export function ToolFinder({ commands, online, onClose, onSelect, datasetSide }) {
  const { t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(true, onClose);
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const list = useRef(null);
  const results = searchTools(online ? commands : [], query, t, datasetSide);
  const label = datasetSide ? t("搜索 {side} 数据集工具", { side: datasetSide.toUpperCase() }) : t("搜索工具和任务");
  const active = Math.min(index, results.length - 1);
  useEffect(() => {
    list.current.children[active]?.scrollIntoView({ block: "nearest" });
  }, [active, query]);
  function handleKey(event) {
    if (event.nativeEvent.isComposing || !results.length) return;
    if (event.key === "Enter") {
      event.preventDefault();
      onSelect(results[active]);
    } else if (["ArrowUp", "ArrowDown"].includes(event.key)) {
      event.preventDefault();
      setIndex((active + (event.key === "ArrowUp" ? -1 : 1) + results.length) % results.length);
    }
  }
  return (
    <div className="modal-backdrop finder-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) onClose(); }}>
      <section className="tool-finder" ref={dialogRef} role="dialog" aria-modal="true" aria-label={label}>
        <header>
          <IconSearch size={20}/>
          <input ref={initialFocusRef} type="text" role="combobox" autoComplete="off" aria-autocomplete="list"
            aria-label={label} aria-expanded="true" aria-controls="finder-options"
            aria-activedescendant={active >= 0 ? "finder-item-" + active : undefined}
            value={query} onChange={event => { setQuery(event.target.value); setIndex(0); }} onKeyDown={handleKey}
            placeholder={datasetSide ? label : t("搜索工具和任务，例如 DST 相似")} />
          <button type="button" className="icon-button quiet" onClick={onClose} aria-label={t("关闭")}><IconX size={18}/></button>
        </header>
        <div className="finder-info" role="status">
          <span>{online ? t("选择任务后先配置参数") : t("服务离线，仅显示工具入口")}</span>
          <span>{t("{count} 项", { count: results.length })}</span>
        </div>
        <div className="finder-options" id="finder-options" ref={list} role="listbox" aria-label={t("搜索结果")}>
          {results.map((item, i) => {
            const task = item.target === "command";
            return <div key={item.target + item.id} id={"finder-item-" + i} role="option" aria-selected={i === active}
              onMouseDown={event => event.preventDefault()} onClick={() => onSelect(item)}>
              {task ? <IconCommand size={17}/> : <IconTool size={17}/>}
              <strong>{item.label}</strong>
              {!task && item.side && <code>{item.side.toUpperCase()}</code>}
              <small>{task ? t("任务") : t("工具")}</small>
              <IconArrowRight size={15}/>
            </div>;
          })}
        </div>
        {!results.length && <p className="finder-empty">{t("没有匹配项，试试缩短关键词或去掉 SRC / DST。")}</p>}
        <footer><kbd>↑ ↓</kbd>{t("选择")}<kbd>Enter</kbd>{t("打开")}<kbd>Esc</kbd>{t("关闭")}</footer>
      </section>
    </div>
  );
}
