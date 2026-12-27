// Only structured challenges can authorize a file-changing action. Text
// parsing of historical CLI questions is solely a presentation aid.
export const confirmations = Object.freeze({
  extract_overwrite: "重新提取并替换已有人脸",
  resize_replace: "归档原件并用本批缩放副本替换原图",
  xseg_remove_mask: "移除已应用的遮罩",
  xseg_remove_labels: "移除手绘标签",
  xseg_fetch_delete: "删除已复制的原图",
  pack_delete: "删除已打包的原图",
  unpack_archive: "解包并归档原包",
  pack_overwrite: "替换已有数据包",
  xseg_fetch_overwrite: "替换已提取的标注文件",
});

export function canType(job) {
  return Boolean(job && !job.exitUnconfirmed && !["train.me", "train.tae"].includes(job.commandId)
    && ["running", "waiting_input"].includes(job.state) && job.inputAllowed !== false);
}

export function canTerminate(job) {
  return Boolean(job && !job.exitUnconfirmed && job.category !== "training"
    && !job.commandId?.startsWith("train.") && (["running", "waiting_input"].includes(job.state)
      || job.state === "stopping" && job.stopRetryId));
}
