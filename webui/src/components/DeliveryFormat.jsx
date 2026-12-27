import { useI18n } from "../i18n.jsx";
import { deliveryExtensions, workflowStep } from "../../shared/workflow-steps.mjs";

export const deliveryChoices = ["encode.mp4","encode.quality"];

export function DeliveryFormat({ value, onChange }) {
  const {t}=useI18n();
  const names=deliveryExtensions(workflowStep(value)).flatMap(ext=>["result."+ext,"result_mask."+ext]);
  return <div>
    <div className="desk-line">
      <strong>{t("交付格式")}</strong>
      <select aria-label={t("交付格式")} value={value} onChange={event=>onChange(event.target.value)}>
        <option value="encode.mp4">{t("仅播放版 MP4")}</option>
        <option value="encode.quality">{t("NUT 母版 + MP4 播放版")}</option>
      </select>
    </div>
    <p>{t("每种格式都生成成片和遮罩，每个视频另附一份 .media.json 回执。共 {count} 件。",{count:names.length*2})}</p>
    <small>{names.join(" · ")}</small>
  </div>;
}
