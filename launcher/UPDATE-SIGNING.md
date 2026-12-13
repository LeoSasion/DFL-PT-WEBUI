# 启动器更新清单与签名验证

[DFL-PT-WEBUI](https://github.com/LeoSasion/DFL-PT-WEBUI) 的启动器关闭了 EXE 和 Git 自动更新。新版 EXE 由用户从发行页手动下载。用户在启动器中明确选择升级应用，安装器按固定来源下载并保留回退材料。

## 文件用途

- 本地 `update-channel.json` 记录预览版本和 GitHub、Gitee 两个清单地址。`tools/verify-version.mjs` 核对这些地址与 C# 常量、启动器程序集和 `release/version.json` 的对应关系。应用版本独立管理。例如启动器 `0.1.8-preview` 对应程序集 `0.1.8.0`。
- 候选 `launcher-update.json` 描述 EXE。它使用三段数字版本（例如 `0.1.8`），包含产品名 `DFL-PT-WEBUI Launcher`、字节数、SHA-256 和 1 至 4 项带提供方名称的 PT 仓库发行资产地址。每份清单最大 64 KiB。旧的 `new-update-channel.ps1` 仍停用。
- `update-signing-policy.json` 定义强制签名起始版本与可信公钥。当前门槛为 `0.3.0`。低于门槛的无签名历史清单可按旧规则通过，输出仍明确标记未经签名验证。若携带签名，必须使用可信公钥并通过 Ed25519 验证。达到门槛后，缺签或没有匹配公钥会失败。

## 离线验证与回退测试

启动器把策略、公钥和验签组件作为只读资源编入 EXE。清单或下载目录无法替换它们。构建时 `prepare-update-verifier.ps1` 校验 [BouncyCastle.Cryptography 2.7.0](https://www.nuget.org/packages/BouncyCastle.Cryptography/2.7.0) 的 nupkg、net461 程序集和许可证摘要，许可证随载荷分发。离线构建需要预先准备匹配的缓存。打包器复核两项资源及其来源。生产公钥列表目前为空，达到门槛的版本会被拒绝。

Node 和 .NET 使用相同的 Ed25519 签名输入。除顶层 `signature` 外，所有字段（包括扩展字段）参与计算，键按 UTF-16 码元排序，数字限安全整数。任一可读取镜像的清单格式、来源或签名无效时停止更新。两端可用时版本、大小和 SHA-256 必须相同。若一端网络不可达，另一端仍须独立通过检查。

替换请求从 schema 2 起携带原始清单。辅助进程复核清单、请求、待替换文件和当前程序的身份。新进程必须在时限内完成可信页面加载、渲染和状态投递，并提供匹配进程与文件的就绪回执。出现启动失败时恢复旧版并尝试重启。schema 1 请求缺少原始清单，升级助手会拒绝并保留旧 EXE。跨此边界升级应通过已单独核验的完整启动器完成。实际升级前仍须单独验收生产密钥、发行来源及真实 WebView2 环境。

## 本地核验

在仓库根目录运行。以下命令只读取本机候选材料，缺少真实候选时仅运行第一条。

```powershell
.\tools\verify-release.ps1 -Mode Configuration
.\tools\verify-release.ps1 -Mode Configuration -UpdateManifest .\release-output\candidate\github.json -MirrorManifest .\release-output\candidate\gitee.json
```

第二条命令分别检查两份候选的版本、下载来源、大小、SHA-256 格式和签名政策，再比较两个镜像的版本、大小和摘要。单独检查历史文件时可调用 `.\_internal\node\bin\node.exe tools\update-channel-signature.mjs verify-policy --manifest <候选清单路径>`。该命令不会下载 EXE。实际 EXE 的字节数和 SHA-256 还需与候选记录核对。

签名工具的 `sign` 和 `verify-policy` 都要求明确传入 `--manifest`，不能把本地通道配置当作候选。自检只用进程内临时密钥。配置测试通过不能证明线上签名、实际更新成功或 Windows Authenticode 状态。缺生产公钥或正式候选清单时，生产签名仍为未验收。
