# DFL-PT-WEBUI 工作台

React 界面与本机 Node 服务支持 ME 和 TAEQI2.1 两种 PyTorch 换脸架构。XSeg 是辅助遮罩工具。服务只监听回环地址，任务经固定命令注册表启动，不接受任意 shell。

从仓库根目录双击 `启动 WebUI.bat`。默认页面为 <http://127.0.0.1:4173>，本地服务为 `127.0.0.1:4174`。准备环境见[安装说明](../docs/INSTALL.md)，工作台操作见[用户指南](../docs/USER_GUIDE.md)。

## 本地开发与验证

安装已准备本机 Node 和 WebUI 依赖。在当前 `webui` 目录内打开 PowerShell，使用项目自带的 Corepack 和锁定的 pnpm。以下命令构建界面并执行隔离测试。

~~~powershell
$nodeBin = (Resolve-Path ..\_internal\node\bin).Path
$env:Path = "$nodeBin;$env:Path"
$env:COREPACK_HOME = Join-Path (Resolve-Path ..).Path ".launcher-install\source\corepack"
& "$nodeBin\corepack.cmd" pnpm build
& "$nodeBin\corepack.cmd" pnpm test
~~~

- [恢复保护和长历史实测](../docs/WORKSTATION_RECOVERY_SCALE.md)记录了真实工作站页面的中断核对、跨页定位和长历史基准。隔离取回会另外保留隔离原件，确认前留足新副本的空间。
- `pnpm test` 通过 `tests/run-isolated.mjs` 创建临时项目，使用合成素材。需要检查真实界面和首屏速度时，可在构建后运行 `& "$nodeBin\node.exe" tests/run-isolated.mjs --benchmark-thumbnails`。见[计时范围和复测说明](../docs/THUMBNAIL_PERFORMANCE.md)。
- `pnpm serve:local`、`pnpm status:local` 和 `pnpm stop:local` 操作实际服务。`pnpm test:e2e` 连接指定的现有服务，默认地址为 4173。需要 Playwright Chromium、Chrome 或 Edge。只在准备好的隔离项目中进行交互测试。
- 默认跳过训练烟测。写入用例会创建模型并保存停止，要求在隔离副本中执行，显式指定测试根目录、本机服务地址和全新的模型名称。单独设置 `DFL_E2E_MUTATING=1` 不满足条件。验收边界见[开发说明](../CONTRIBUTING.md)。

## 项目与模型

「模型训练」选择任务和模型。「训练总览」展示训练预览、损失和控制。「质量诊断」读取可比较快照。ME 支持运行中生成评测快照，TAEQI2.1 使用[停训评测](../docs/TAE_EVALUATION.md)。

默认项目位于 `workspace`，其他项目位于 `workspaces/<项目标识>`。各自的 `model` 和 `.webui` 保存模型与任务。`server/workspace-manager.mjs` 核对 `metadata.json` 中的模型族和名称，ME 对应 `me.pt`，TAEQI2.1 对应 `tae.pt`。两种检查点不可互换。模块、状态机及恢复入口见[开发索引](../CONTRIBUTING.md)。

## 中断后的核对

- **任务提交**　从「新建任务」或「空间与恢复 → 待核对事项」按原编号查询。损坏的回执会保留。若同项目中只有一个任务匹配，先查看它的终端。找不到唯一记录时，请对照队列、时间和实际产物。确认核对完毕后，使用「新建任务 → 已人工核对，结束查询」解除本标签页的等待。结束查询不会修改磁盘证据或重新提交。
- **终止普通任务**　在任务队列检查提示。记录写入失败、终止调用失败或 5 秒后仍无退出回执时，进程仍在就保留占用。核对终端后可选择「核对后重试终止」，再次确认。重复点击或旧窗口使用过期确认均不会再次发送。服务重启后无法取得原终端，只复查是否退出，不对历史进程号执行终止。
- **项目流程**　每一步在开工前保留步骤提交编号。服务重启后，若流程记录还没写回任务编号，则按原步骤提交编号查找唯一匹配的任务。已完成的步骤需确认后复核产物，失败或取消才允许确认重试。缺失或冲突时先查证原任务，结束旧流程后再决定是否另建。
- **成片与遮罩**　副本摘要和配对证明分开显示，详见[视频交付](../docs/VIDEO_DELIVERY.md)。
