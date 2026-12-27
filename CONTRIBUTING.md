# 参与项目

使用反馈和代码改进通过 GitHub Issues / Pull Requests 提交。程序代码在 `_internal/DeepFaceLab`、`webui` 和 `launcher`，发布工具在 `tools`；安装与发布步骤见 `docs/INSTALL.md` 和 `docs/RELEASE_PACKAGING.md`。

说明修改解决的问题、用户能够看到的结果及已执行的检查。没有执行的测试如实标记，避免将特定设备上的开发记录写成所有环境都通过。新数据读取或训练改动应保留保存、停止、恢复能力；复现用小模型、有自动停止和一小时总预算，当前不要求长训或双卡验收。

个人素材、训练检查点、运行状态、部署绑定和本机旧截图保持在 Git 忽略目录；公开示例使用有来源说明的材料。项目遵循根 GPL-3.0，保留上游文件的作者和许可记录。

工作站的历史修复见[架构与交互回归记录](docs/WORKSTATION_AUDIT.md)。原件保护、项目接续和成片交付的验证方法见[三阶段计划与验收](docs/WORKSTATION_RELIABILITY.md)。

## 代码与状态归属

| 改动范围 | 先核对 | 关键约定 |
| --- | --- | --- |
| 项目与本地服务 | [项目标识](webui/shared/project-identity.mjs)、[运行路径](webui/server/paths.mjs)、[服务入口](webui/server/app-server.mjs) | 切换后以服务实际报告的项目和可用工作区为准。清单读取失败时保留错误，不能当成空项目。 |
| 进程任务 | [固定命令注册表](webui/server/command-registry.mjs)、[任务管理](webui/server/job-manager.mjs)、[界面同步](webui/src/runtime/useRuntime.js) | 任务编号标识一次执行。任务的展示状态、进程退出证明与文件保存回执需要分别核对。 |
| 后台操作 | [操作管理](webui/server/operation-manager.mjs)、[子进程管理](webui/server/helper-process.mjs) | 排队、执行、请求取消和确认退出分开处理。连接中断时按原操作编号核对，不能自动重复写入。 |
| 跨步骤流程 | [步骤清单](webui/shared/workflow-steps.mjs)、[流程控制](webui/server/workflow-manager.mjs)、[来源记录](webui/server/lineage.mjs) | 页面和命令行共用允许的步骤与交付格式。接续时核对任务编号、命令和产物来源。 |
| 人脸与交付文件 | [素材管理](webui/server/asset-manager.mjs)、[展示缓存](webui/server/view-cache.mjs)、[成片版本](webui/server/delivery-center.mjs) | 缓存只用于展示。写入、恢复、合成与编码前要按各自流程重新核对原件和回执。 |
| 模型与训练 | [ME](_internal/DeepFaceLab/ME_README.md)、[TAEQI2.1](docs/TAE.md)、[保存与恢复](docs/TRAINING_RECOVERY.md) | 两个换脸架构各自保存检查点。XSeg 属于辅助遮罩工具。只读预训练底模、原始日志与独立备份应保持不变。 |
| 安装与升级 | [启动器](docs/LAUNCHER.md)、[运行环境](launcher/runtime-README.md)、[分发清单](docs/RELEASE_PACKAGING.md) | 本地开发树、启动器固定来源与既有发行件分别核验。应用版本相同也不能推断内容一致。 |

[共享状态定义](webui/shared/task-states.mjs)区分进程任务的 `state` 和后台操作的 `status`。任务即使显示为 `orphaned`，只要 `exitUnconfirmed` 为真，就仍占用工作区。后台操作的 `cancelling` 尚未结束，`interrupted` 表示中断。项目流程还记录自己的当前步骤和修订号。修改状态时应同时检查任务队列、操作卡片、项目切换与服务重启。

## 从仓库根目录验证

安装并构建 WebUI 后，以下检查可复用[本地环境](webui/README.md)。

~~~powershell
$node = ".\_internal\node\bin\node.exe"
& $node webui/tests/run-isolated.mjs
& $node tools/verify-workstation.mjs --check
~~~

首条命令在临时项目执行隔离回归。第二条检查当前分发清单、WebUI 构建和本机独立启动器构建凭据，需要已有相应产物。[工作站验收记录](docs/WORKSTATION_UPGRADE.md)说明完整构建与浏览器检查的写入范围。修改 ME 训练桥时，另按[短程验收](docs/ME_SHORT_RUN_ACCEPTANCE.md)核对真实保存、停止、续训和预测。性能测量时记录缓存状态、样本数和计时范围，可参考[缩略图实测](docs/THUMBNAIL_PERFORMANCE.md)。
