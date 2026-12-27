# 0.1.7-preview 开发阶段的本地验收记录

以下数据和复验步骤对应当时的快照。当前版本请按[发布打包与文件校验](RELEASE_PACKAGING.md)及当次发行回执核对。

## 安装前如何判断功能

首次安装页点「查看版本与功能」。就绪页点「升级应用 / 备份与回退」，可在确认前核对项目、当前版本、目标提交、ZIP 摘要、功能和回退范围。目标变化时需重新查看。版本和功能清单没有对应关系时，界面会提示查阅随包文档。

当时启动器的固定来源指向 `86bec04ee55f`。该快照和开发源码的应用版本都是 `0.1.7-preview`。固定快照支持提帧、人脸提取、相似组复核、隔离恢复、XSeg、ME 和 TAEQI2.1、合成小样、视频及 DFM 导出。请用随包的 `docs/USER_GUIDE.md`。开发版流程模板、交付中心、新版「空间与恢复」和本次传统编辑器保护不能按相同版本号推断为已发布。

升级前保存并停止任务，关闭 WebUI 与传统终端。升级会备份并替换源码，重新准备前端依赖并构建 WebUI。工作区、模型、本地配置和 Python 运行环境保留。安装缓存要留足磁盘空间。构建或核验失败时启动器尝试回退。若意外中断，保留整个 `.launcher-install`，重开启动器选择「恢复未完成的升级」。成功归档后备份留在 `upgrade-backup-*`，没有一键降级入口。详见[启动器说明](LAUNCHER.md)。

## 冻结源码复测

重新生成本地测试 ZIP 后，逐项核对其中的 748 个源码文件。压缩包内的 `release/source-files.json` 与冻结清单逐字节一致，按项目的换行规范重算各文件摘要也全部匹配。验收归属如下。

| 核对对象 | SHA-256 |
| --- | --- |
| 冻结清单的文件列表，按 `tools/release-snapshot.mjs` 计算 | `e1bfceb5f2d8beddf9b9f8bb06ea498458962fb2a2487e66433981e1b8102516` |
| `release/source-files.json` 原始文件 | `6d1c51f99d32830924038949b3991de821f20b9849a41627ade9cffe2682fc4e` |
| 最终本地候选 ZIP | `a16474e745e0ce9d204f3155f6407923ddba296f9e53b8d7d03968c6b8c76ea2` |

候选 ZIP 共 1,182 个文件，包含清单内源码和额外的测试、说明及资源。文档目录只纳入 Markdown 和四个逐一核对摘要的公开练习片。ZIP 的目录编号由本地内容生成，不对应公开提交。本页复测记录在打包后补写，未改动冻结源码或清单。

| 测试 | 结果 |
| --- | --- |
| 本地离线全新安装 | 真实 Windows PowerShell 脚本向含中文和空格的新目录安装候选 ZIP。全部 1,182 个文件与压缩包逐字节一致，安装回执匹配。复用已有 Node 与前端依赖，在安装目录执行 Vite 生产构建，144 个输入、41 个输出通过构建回执检查。 |
| 从前一应用版本升级 | 从本地 Git 的 `0.1.6-preview` 快照 `7703fa1e9d9d` 重打基线 ZIP，实际安装、升级并归档。按原包及候选包逐文件核对。 |
| 从同版本早期快照升级 | 从 `86bec04ee55f` 本地重打基线 ZIP。升级后完整复核源码和归档状态。 |
| 损坏及中断 | 错误 ZIP 摘要在修改源码前被拒绝。另一路应用正确候选后以部分构建输出模拟失败，调用真实回退脚本。恢复后逐文件核对原包，确认新增源码撤回，两类工作区、配置、依赖和构建的合成样本保持原值。 |
| 命令行与恢复 | 在安装目录复跑 41 个隔离测试，全部通过。另用真实 node-pty 和项目 Python 保存元数据并核对回执。重跑 Qt 离屏窗口交互，再由 Web 恢复服务预览并恢复保存和移走各一批，内容与备份逐字节一致。 |

两次成功升级均返回 `complete` 并保留各自的归档。独立回退测试返回 `rolled-back`。以下记录编号可与对应测试目录的 `.launcher-install/upgrade-last.json` 核对。

| 测试目录 | 归档目录 |
| --- | --- |
| `v6` | `upgrade-backup-28f910ae1dce4cb6812e0f8063e9c234` |
| `upgrade` | `upgrade-backup-48f4d8c240c54a008e2c96072558dde7` |
| `rollback` | `upgrade-rollback-148a9111552446ae98a98f47cb814cbd` |

## 独立验收和历史记录

此前的 1,176 文件测试包 SHA-256 为 `b93dd467717abf775a7cdc7e1d17fd164e5a0713668109074a6e2065c0ad2405`。最终候选已包含该轮之后补入的派生图写入互斥和编译输入清单改动。

启动器界面单独通过 Chrome 模拟原生桥接的浏览器回归和生产构建，共 33 项。覆盖查看清单、取消、目标切换、未知快照、维护阻断和中断恢复。

原生启动器候选单独离线编译，载荷编号 `dea28bc068f4f759d5721aa1`，EXE SHA-256 为 `a71a6be06f61a4272e9f965669ad92b71a1d7e95d84f1b0e53b864a5e9ff20b6`。已验证 37 个嵌入文件、2 个校验资源、78 个编译输入。用独立临时设置目录检查环境读取、项目状态、升级恢复，合成项目文件未改变。

本轮未联网安装全套运行时，未在空白实体电脑测试驱动、WebView2 或 GPU，也未验证正式公开下载物。升级的构建故障与旧依赖使用合成样本，未触发原生宿主的自动回退分支。没有替换根目录启动器、改动固定发行来源或对外发布。

## 复验

在已准备项目本地工具链的 Windows 开发目录中运行以下命令。源码安装脚本使用独立临时目录，重测当时的固定快照和开发目录。前一版本升级、安装后前端构建及跨端恢复是本轮单独执行的补验。

```powershell
.\.venv\Scripts\python.exe -I -B tools\verify-local-source-upgrade.py
.\.venv\Scripts\python.exe -I -B -m pytest -q -p no:cacheprovider tools\tests\test_legacy_media_guard.py
.\.venv\Scripts\python.exe -I -B tools\xseg-qt-acceptance.py --offscreen --output (Join-Path $env:TEMP ([guid]::NewGuid().ToString('N')))
powershell.exe -NoProfile -File launcher\build-host.ps1 -NoDownload -OutputDirectory launcher\bin\workstation-upgrade
.\.venv\Scripts\python.exe -I -B launcher\tests\inspect-built-launcher.py
```
