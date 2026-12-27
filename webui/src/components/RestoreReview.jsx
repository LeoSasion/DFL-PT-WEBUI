import { useI18n } from "../i18n.jsx";

const bytes = n => n < 1024 ? n+" B" : n < 2**20 ? Math.ceil(n/1024)+" KiB" : (n/2**20).toFixed(2)+" MiB";

export function canRestore(preview, confirmed) {
  return preview?.storage.ready && !preview.conflicts.length && (preview.trusted || confirmed);
}

export default function RestoreReview({preview, confirmed, onChange}) {
  const { t, language } = useI18n();
  const {storage,source,target,conflicts,originStatus} = preview;
  const jobs = value => [value?.jobId,value?.framesId].map(id => id || "—").join(" / ");
  return <section style={{overflowWrap:"anywhere"}}>
    <p>{t("独立副本需要 {needed}，可用 {available}（已预留 {reserve}）。",
      { needed:bytes(storage.requiredBytes), available:bytes(storage.usableBytes), reserve:bytes(storage.reserveBytes) })}</p>
    {!storage.ready && <p role="alert">{t("恢复可用空间不足，请释放空间后重新预检")}</p>}
    {conflicts.length>0 && <p role="alert">{t("存在同名文件，已阻止恢复。")}{conflicts.join(language==="zh"?"、":", ")}</p>}
    {!preview.trusted && <>
      <p role="alert">{originStatus==="different" ? t("来自其他批次，导入后不能确认属于当前提脸任务。")
        : t("无法核实隔离来源，导入后不能确认属于当前提脸任务。")}</p>
      <p>{t("提脸 / 提帧任务")}<br/>{t("隔离时")} · {jobs(source?.origin ?? source)}
        <br/>{t("当前目标")} · {jobs(target)}</p>
      <label><input type="checkbox" checked={confirmed} onChange={e=>onChange(e.target.checked)}/>
        {t("我已核对来源，同意导入并保留独立原件")}</label>
    </>}
  </section>;
}
