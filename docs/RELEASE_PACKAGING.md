# 发布打包与文件校验

`tools/build-release.py` 生成文件清单、源码 ZIP、Windows 便携 ZIP 和 SHA-256。便携预览读取本项目 `.venv` 的包信息，正式便携构建还会导入并核对 PyTorch 等依赖。打包不会安装依赖或执行训练。`tools/package_release.ps1` 默认只预览。旧 RAR、外部 node_modules 和包含 Git 历史的参数会被拒绝。

## 分组验证

在仓库根目录使用 Windows PowerShell。验证脚本默认运行 `Full`，日常检查建议显式选择前两组。

| 命令 | 检查范围 |
|---|---|
| `.\tools\verify-release.ps1 -Mode Configuration` | 项目 Node、版本与双源配置、翻译和临时密钥签名测试。可用 `-UpdateManifest` 与 `-MirrorManifest` 指定本地候选清单。缺少候选时明确标为未验证，详见[更新通道说明](../launcher/UPDATE-SIGNING.md)。 |
| `.\tools\verify-release.ps1 -Mode Offline` | 增加两处 Python 合成数据回归、临时项目中的 WebUI 测试、启动器 UI、终端桥和隔离 Pester 测试。本组使用已准备的依赖和本机回环通信，跳过 Corepack 激活、安装、真实训练、硬件验收、正式构建和服务冒烟。 |
| `.\tools\verify-release.ps1 -Mode Full` | 在独立候选目录检查源码快照，激活固定 pnpm、调用运行时验证，扩展到两处 Python 目录的 CPU 测试（含合成小模型训练和临时安装夹具）、完整启动器测试、WebUI 构建与冒烟。此组可能联网或改动候选环境。仅此组允许 `-InstallDependencies`。 |

`Offline` 选取 `_internal/DeepFaceLab/tests` 和 `tools/tests` 内的具体文件。可用 `-SkipPythonTests`、`-SkipWebuiTests`、`-SkipLauncherTests` 分批定位失败。启动器构建、工作站运行时探测与会写持久审计目录的准备测试留给 `Full`。两组 Python 回归均排除读取真实工作区证据和实际双卡的用例。单卡训练闭环、显卡适配、在线安装、生产公钥和正式候选签名各自单列证据。

本地检查只反映所选项目。源码定稿后在候选副本运行 `.\_internal\node\bin\node.exe tools\release-snapshot.mjs write`，审查清单差异，并用 `-Mode Configuration -CheckSourceSnapshot` 复核。先保留原工作区中未提交与未跟踪的源码，再建立干净候选。旧版固定来源、EXE、便携包和校验文件保持原样。

### 安装回执与版本检查

源码包和便携包在各自的 `release/installation.json` 写入 `manifestSha256`，计算对象是实际加入包内的 `release/source-files.json` 完整文件。启动器从固定 ZIP 安装或升级时按相同方式绑定回执。应用提交 P 中可能只有旧版的固定来源。若当前版本没有对应的内置记录，「版本与反馈」只对回执和本地清单核验通过的官方固定 ZIP 安装显示回执中的提交。界面仍标记为「已验证安装」，只有独立的同版本固定来源与当前提交吻合时才显示「固定发行版」。重新生成本地清单不会更新安装回执。反馈里的 `source.status` 描述清单内文件，`receiptStatus` 表示回执匹配、缺失、未绑定或不一致。来源字段的显示条件见[启动器说明](LAUNCHER.md#如何核对安装来源)。

`tools/verify-version.mjs` 核对两个安装脚本、根目录 BAT、启动器常量、运行时清单和 WebUI 的版本约束，并比对两个安装脚本中的 Node 归档摘要。`tools/verify-workstation.mjs --check` 和 `--ci` 都执行这一步。Windows CI 根据版本文件选择 Node，在测试副本逐项改变版本来验证拦截，再用项目内 Pester 4.10.1 执行隔离安装与升级测试。已准备测试依赖时，可以运行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/run-launcher-tests.ps1 -InstallationOnly` 单独复测。

### 开发检查与启动器发行检查

应用源码提交 P 公开后才能取得它的固定 ZIP 摘要，随后在启动器提交 Q 更新 `release/source-pin.json`。两步都需要保留固定提交的 Git 历史。普通 Windows CI 通过完整检出获取它。

| 时点 | 检查 | 通过条件 |
| --- | --- | --- |
| 开发和准备 P | `tools/verify-workstation.mjs --ci` 或已有本机构建时的 `--check` | 上一份固定来源的产品、版本、代码树、归档根目录和摘要格式与其记录对应。允许本次版本或清单领先。仍须复核当前源码清单和构建。 |
| 准备发行 Q | `tools/verify-workstation.mjs --ci --release`，或手动触发 Windows 工作流并勾选 `release` | 上述检查通过，当前工作树干净，应用版本和分发清单都与 P 一致。启动器打包还会复核来源版本、代码树和清单。 |

在仓库根目录用项目 Node 执行以上脚本。仅追加 `--release` 会进入本机完整验证流程。复用已有本机构建时可用 `--check --release`。这些检查不下载 ZIP，也不替代实际文件的 SHA-256 核对或公开发行授权。发布前另按[启动器说明](LAUNCHER.md)核对实际来源和资产。

在干净的启动器提交 Q 上，另用项目 Python 运行 `tools/verify-fixed-source.py <实际下载的 fixed-source.zip>`。该步骤先比对归档 SHA-256，再核对提交、目录、清单和所有文件的原始字节，包含测试和文档。GitHub 的 ZIP 和本地归档可能使用不同的压缩参数，不能用本机 ZIP 的摘要替代公开下载的摘要。只有逐项复核工作站指南及其截图后，才将 `workstationGuideCommit` 写为应用提交 P。历史快照缺少该字段时保留原有说明。

分发时请同时保留 `release/build-integrity.mjs`、`release/source-integrity.mjs` 和 `tools/dist-provenance.mjs`。只读模式 `check` 核对构建来源与产物。日常启动与源码安装使用 `ensure`，仅在离线且所需源码与依赖完整时自动重建。启动器内嵌同一核验模块，读取环境状态时不运行所选项目中的前端构建脚本。旧构建只有输入记录时，需要重新构建才能获得完整回执。

## 先预览

在仓库根目录运行：

```powershell
.\tools\package_release.ps1 -Command preview -Kind both -CudaRuntime cu128 -WritePlan
```

输出每种包的文件数、原始总字节数、材料分类、JavaScript 依赖和说明，并将路径与大小清单写入忽略目录中的 `release-output/source.plan.json` 和 `portable-cu128.plan.json`。同名预览清单默认不覆盖。重新盘点时使用新的输出子目录，或明确加上 `--force-plan`（PowerShell 入口为 `-WritePlan -ForcePlan`）。预览不会创建 ZIP，也不会执行应用。正式构建和预览均从指定提交的 Git blob 导出源码，提交最终改动后再复核。

便携预览与构建使用 `.venv/Scripts/python.exe`。PowerShell 的 `-CudaRuntime cu126` 和 Python 的 `--cuda-runtime cu126` 选择 Pascal 版本，默认值 `cu128` 适用于 Blackwell。选择必须匹配已安装的 Torch 变体。脚本不会自动切换运行时。每个版本和 CUDA 变体使用独立的新输出目录，避免同名校验文件或 XSeg 资源冲突。

源码包包含指定提交中的可分发 tracked 文件，包括测试、验收工具和复现文档；不带 `.git` 或任何历史记录。发现具体私人资产时，在发布前删除/取消跟踪，或在 `release/package-config.json` 的 `sourceExclude` 中逐项列出。私有 `workspace` / `workspaces`、QA 运行结果、日志、安装缓存和本机状态不会因存在于磁盘而进入包。

便携包在源码快照基础上按配置排除测试目录、设计草图和私有 QA 证据，保留小体积说明文档和现有说明引用的检查脚本，再纳入已有的 WebUI 构建产物、launcher 可执行文件、项目独立 Python base、venv 的生产包、Node、FFmpeg 发行材料、辅助权重和许可。它不纳入整个工作目录、launcher/vendor、安装器缓存、外部工具、旧项目运行环境、Playwright、pnpm store、pip 下载缓存、Python 字节码或 pytest 临时依赖。第三方包中供运行时导入的 `testing`/`cache` 等模块仍保留，避免误删生产模块。

JavaScript 依赖从 `webui/package.json` 的 `dependencies` 和已安装的 optional/peer 依赖解析，文件链接被转换成普通文件，所有真实来源必须位于当前仓库的 `webui/node_modules`。不会使用全局包目录。当前启动器和本地管理器需要 Vite/esbuild，且源码时间发生变化时可重建 UI，因此便携包保留这些生产依赖；不从 `devDependencies` 收集 Playwright。`node-pty` 的 Windows x64 native binding 和辅助 DLL/EXE 必须随包保留。

`.venv/pyvenv.cfg` 在包中采用无本机绝对路径的版本，启动时现有 `launcher/setup-runtime.ps1` 会写入当前位置。venv 只纳入 `Scripts/python.exe`、`pythonw.exe` 及生产 site-packages；不会打包带本机路径的激活脚本或无关开发命令入口。Python 包的 `.dist-info`、licences、CUDA DLL、Qt 运行库及 pip 模块保留，便于识别许可和维护。Python base 的 `ensurepip` 随附 wheel 属于创建/修复 venv 的必要材料，保留在包中；site-packages 中残留的 wheel 文件及下载缓存不纳入。

## 生成发布材料

源码包与便携包的正式构建均要求干净的 Git 工作区，包括未跟踪文件。两个包都会用项目 Node 验证当前提交的源码清单，范围包括 WebUI 的 HTML 入口、根目录的 `install-source.bat`、`启动 WebUI.bat`、`传统命令菜单.bat` 和 `_internal/setenv.bat`。源码完整性检查只核对列出的根目录脚本名。安装检查按该版本清单中已有的条目逐项核验，旧清单缺少新增入口时保留原核验范围。提交前先确认新增、删除与内容变化符合预期。便携包还会检查以下内容。

- WebUI 在候选副本完成打包和本地 worker 准备后生成第 2 版构建回执。执行 `tools/dist-provenance.mjs check` 分别核对构建输入、输出路径和产物字节，检查网页直接引用的本地资源和 worker。旧回执只记录输入，须重新构建。检查失败时先定位差异，不要直接重写回执。
- 在同一副本构建启动器，核对入口 EXE、宿主、程序集、内嵌验签组件、脚本、UI、源文件回执与 Git 中实际打包的文件。旧宿主或不匹配的来源会阻止打包。已具备固定 SDK 和验签依赖时可用 `launcher/build-host.ps1 -NoDownload`。
- 构建与回读通过只证明本地候选的一致性。生产更新还需要对应公开提交、真实候选清单和发布签名。不得用本地临时提交替换生产来源或旧版固定来源。

```powershell
.\.venv\Scripts\python.exe -I -B tools\build-release.py build --kind both --cuda-runtime cu128 --output-dir release-output\candidate-cu128 --max-part-mib 1900
```

版本从该提交的 `release/version.json` 读取。新便携文件名、归档索引和文件清单会标记 Torch 变体，例如 `DFL-PT-WEBUI-<版本>-portable-cu126.archive.json`。旧版本无此字段时仍可按原索引校验。下列 `0.1.1-preview` 名称仅用于识别历史包。

```text
DFL-PT-WEBUI-0.1.1-preview-source.zip
DFL-PT-WEBUI-0.1.1-preview-source.manifest.json
DFL-PT-WEBUI-0.1.1-preview-source.archive.json
DFL-PT-WEBUI-0.1.1-preview-portable.zip.part001
DFL-PT-WEBUI-0.1.1-preview-portable.zip.part002
...
DFL-PT-WEBUI-0.1.1-preview-portable.manifest.json
DFL-PT-WEBUI-0.1.1-preview-portable.archive.json
XSeg_256.pth
restore-release.ps1
SHA256SUMS
```

未超过分卷大小的 ZIP 保持单个文件；超过时自动拆成普通二进制分卷，不依赖 RAR/7-Zip。默认每卷最多 1900 MiB，留在 GitHub 2 GiB 单文件上限以内。归档内部固定顶层目录为 `DFL-PT-WEBUI`。分卷需要构建磁盘暂时容纳完整 ZIP 和分卷，工具保守要求至少两倍原始总大小的空闲空间。现有同名材料不会被覆盖；重做时使用新的 `release-output/` 子目录。

每个 `.manifest.json` 记录构建所用源码提交、代码树 SHA、配置 SHA、包类型以及每个 payload 文件的路径、字节数、SHA-256 和材料类别。包内含相同 `RELEASE-MANIFEST.json` 和逐文件 `PAYLOAD-SHA256SUMS`。manifest 不对自身递归计算摘要。`.archive.json` 描述完整 ZIP 及分卷的尺寸和 SHA-256。运行时文件或目录的实际路径指向项目私有目录时拒绝打包。新索引的 `sidecars` 列出独立通用 XSeg 权重和恢复脚本，校验外部 `SHA256SUMS` 时要求同时覆盖选定索引、清单、所有分卷和这些附带文件。旧索引仍按其实际声明核验。哈希只能检出损坏和内容不一致，不能认证发行者。

若公开仓库采用没有本机开发历史的干净首提交，可以显式指定公开快照仓库。工具要求公开提交与当前 `--ref` 的 Git tree 完全相同，manifest 只记录公开 `sourceCommit` / `sourceTree`：

```powershell
.\.venv\Scripts\python.exe -I -B tools\build-release.py build --kind both --cuda-runtime cu128 --source-commit '<public-root-commit>' --source-repository '<public-snapshot-repository>' --output-dir release-output\candidate-cu128
```

辅助权重的路径与固定 SHA 在配置中逐项列出。[打包清单](../release/package-config.json)中的 S3FD、2DFAN、3DFAN 共三个 `.npy` 文件，来源审查确认它们存在于固定 iperov/DeepFaceLab 上游树、该仓库根许可为 GPL-3.0；没有发现单独的权重许可文本。`licenseStatus: verified` 表示上游来源和仓库许可依据已核对，不表示存在单独的权重授权声明。SFace 使用专门的 Apache-2.0 文本。配置记录审查依据，禁止在来源审查尚未确认时静默捆绑。`--weights download` 可生成省略上述三个 `.npy` 文件的运行包，使用 S3FD 或 FAN 兼容提取模式前需执行 `tools/prepare-vision-runtime.ps1`；脚本按 SHA 检查下载文件。通用 XSeg 推理权重是两类发行包的必需资产，由 `release/generic-xseg.json` 固定来源、完整张量转换及散列；即使使用 `--weights download`，也必须将它实际放入源码包和便携包。缺失或散列不符会阻止构建。原包 GPL 许可、摘要及 WF 类型元数据一并保留。发行页另附同一个 `XSeg_256.pth`，供 Git 克隆安装按 SHA 获取；下载源码或便携包无需另下此资产。

## 用户恢复与展开

下载同一种包的全部 `.partNNN`（或单个 `.zip`）、对应 `.archive.json` / `.manifest.json`，以及 `restore-release.ps1` 和 `SHA256SUMS`，放在同一个目录。该脚本只要求本次包的相关文件；源码和便携包可以分别下载。运行一条命令：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\restore-release.ps1 -ArchiveIndex .\DFL-PT-WEBUI-0.1.1-preview-portable.archive.json -Destination .\unpacked
```

脚本校验索引、manifest、每个分卷和重组 ZIP，再检查 ZIP 文件路径和尺寸，展开至 `unpacked/DFL-PT-WEBUI`。目标目录须不存在或为空；已有文件不覆盖。恢复脚本不启动程序。临时重组 ZIP 会在结束后删除，下载的分卷保留。源码包同样使用此命令，修改索引文件名即可。

## 从清单只读核验

```powershell
.\_internal\python_base\python.exe tools\build-release.py verify --archive-index release-output\DFL-PT-WEBUI-0.1.1-preview-portable.archive.json --sha256sums release-output\SHA256SUMS
```

核验器直接读取单 ZIP 或分卷，不重组、不解压、不改文件。它检查每卷和完整 ZIP 的哈希、manifest 一致性、唯一文件路径、精确文件集合、尺寸、逐 payload SHA-256 与清单总数。`--sha256sums` 可选；指定时会检查该文件列出的所有已发布材料，因此该只读命令需要其列出的源码与便携材料都已下载。只下载一种包时省略此参数，其归档索引仍覆盖该包的所有分卷及 manifest。
