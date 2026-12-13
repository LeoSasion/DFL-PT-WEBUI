import { searchTaskCommands } from "./task-configuration.js";

export const toolTabs = [
  { tab: "quality", label: "质量方案", sided: true },
  { tab: "audit", label: "数据审计", sided: true },
  { tab: "extract", label: "提取复核", sided: true },
  { tab: "merge", label: "合成复核" },
  { tab: "video", label: "视频时间线", sided: true },
  { tab: "metadata", label: "元数据与打包", sided: true },
  { tab: "export", label: "模型导出" },
  { tab: "atlas", label: "姿态图谱" },
  { tab: "image-tools", label: "图像工具" },
  { tab: "migration", label: "覆盖清单" },
  { tab: "commands", label: "命令目录" },
];
const toolModes = {
  audit: [["quality", "质量审计", "blur 模糊"], ["similarity", "相似组清洗", "重复 去重 duplicates"], ["roles", "按角色分组", "人物 身份 person"]],
  quality: [["best", "最佳训练人脸"], ["restoration", "源帧修复"], ["masks", "辅助遮罩"]],
};

// Keep matching SRC / DST utilities adjacent in the two-column catalog.
export function pairedCommands(commands) {
  const groups = new Map();
  for (const command of commands) {
    const key = command.id.replace(/(^|[._])(src|dst)(?=$|[._])/, "$1side");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(command);
  }
  return [...groups.values()].flat();
}

export function searchTools(commands, query, t, datasetSide) {
  const pages = [
    { id: "queue", label: t("任务队列与恢复"), shortLabel: "历史 终端 日志 失败 重试 jobs history logs", target: "queue" },
    { id: "environment", label: t("工具链检查"), shortLabel: "环境 依赖 版本 CUDA PyTorch Python FFmpeg FFprobe XSeg YOLO TUFA", target: "environment" },
  ];
  for (const { tab, label, sided } of toolTabs) {
    for (const [mode, name, aliases] of toolModes[tab] ?? [[null, label]]) {
      for (const side of sided ? ["src", "dst"] : [null]) {
        pages.push({
          id: [tab, mode, side].filter(Boolean).join("."),
          label: mode ? t(label) + " · " + t(name) : t(label),
          shortLabel: [label, name, aliases].join(" "),
          side, target: "tools", focus: { tab, mode, side },
        });
      }
    }
  }
  const entries = datasetSide ? pages.filter(page => page.side === datasetSide) : pages;
  const tasks = datasetSide ? commands.filter(command => command.side === datasetSide
    && ["dataset", "extract", "sort"].includes(command.category)) : commands;
  return [...searchTaskCommands(entries, query), ...searchTaskCommands(tasks, query).map(command => ({
    id: command.id, label: command.label, side: command.side, target: "command",
  }))];
}
