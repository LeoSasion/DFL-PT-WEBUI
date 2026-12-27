# 人脸缩放与 XSeg 草稿保护

## 传统缩放与 Web 终端

从 SRC 或 DST 的「调整 aligned 尺寸」或传统菜单进入。每次把副本单独写入同侧的 `aligned_resized/resize-<批号>`。先检查终端给出的路径和数量，再决定是否替换。直接回车、拒绝、输入中断都保留原图。选择「保留原图」仍会完成副本生成。

选择「归档原件并用本批缩放副本替换原图」后，同侧事务先验证、归档原件，再提交副本。原件和回执位于 `aligned_history/faceset-<编号>/`。用终端的「恢复预览」核对范围后恢复。回执的 `group_id` 对应副本批号。任务异常中断时先核对恢复记录，勿手动移除锁文件。若输出已被外部编辑，先另存并核对冲突。事务只保护纳入本批的原件，生成失败时可能留有不完整的独立副本，系统不会递归清理它们。

旧版复现使用临时目录、单张 128 像素合成 DFLJPG 和真实 `main.py facesettool resize`。第一次输入 256、same、n，原图不变，旧副本 001.jpg 已丢失。再次输入 256、same 后直接回车，原图变为 256 像素，旧目录及嵌套的 old/saved.txt 一起消失。两个旧进程均返回 0。

## 同一标签页中的 XSeg 草稿

看到「本页已暂存」后，即使刷新也能在同一标签页、同一项目、同一侧找回编辑。重新选中带「本页草稿」的图片，点「预览草稿」检查闭合轮廓和虚线顶点，再点「恢复草稿」。只有闭合后主动写入 JPG 才提交。原图完整 SHA-256 或尺寸变化时只允许单独预览旧轮廓，不能恢复到新图。丢弃需要再次确认。撤销回原始状态或成功写入时清除对应草稿。

使用 sessionStorage 暂存轮廓、未闭合点、区域类型、作用范围与原图版本，不缓存图片或撤销栈。关闭标签页、清除浏览器数据或更换访问端口后不保证恢复。每个标签页最多暂存 48 张，单份上限 384 Ki 字符、128 个轮廓、8192 个点，另受浏览器配额限制。超限或存储不可用时显示警告，不自动挤掉其他草稿。写入 JPG 仍按原有 DFL 标注限制检查。

## 本地验证

在仓库根目录用项目运行时验证，均使用合成文件、临时工作区和隔离构建。

```powershell
.venv/Scripts/python.exe -m pytest _internal/DeepFaceLab/tests/test_faceset_resize_safety.py _internal/DeepFaceLab/tests/test_media_safety.py _internal/DeepFaceLab/tests/test_auxiliary_tools.py::test_metadata_restore_mask_export_and_resize_keep_dfl_data -q
_internal/node/bin/node.exe webui/tests/run-isolated.mjs --only xseg-draft output-parser-prompts dataset-browser-layout task-configuration terminal-channel
_internal/node/bin/node.exe webui/tests/run-isolated.mjs --resize-draft --build --no-guide
_internal/node/bin/node.exe webui/tests/run-isolated.mjs --xseg-transfer --build --no-guide
```

- Python 112 项通过。覆盖同侧占用、重复、空回车、EOF、外改、同内容换文件、增加文件及在移出第一张后强制退出。回执预览、恢复、再次恢复成功，原图逐字节一致。
- Web 32 项通过。隔离浏览器经真实 ConPTY 调用缩放，拒绝直接发送 y 和过期确认。两批副本和既有文件均保留，确认替换后通过界面恢复全部 3 张原件。
- 浏览器验证中英文预览、刷新、未闭合排除区、冲突只读和丢弃。恢复草稿前后 JPG 均未变，主动保存恰好一次 PUT。另验跨页继承、粘贴、撤销、宽高比拒绝和 SRC/DST 回读。
- 未在真实素材、真实项目或模型上验证。未模拟机器断电。
