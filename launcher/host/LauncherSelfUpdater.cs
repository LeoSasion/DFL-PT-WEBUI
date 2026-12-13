using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace DflPtWebUi.Launcher
{
    internal static class LauncherSelfUpdater
    {
        private const string ApplyUpdateArgument = "--apply-update";
        private const string SkipUpdateArgument = "--skip-update-once";
        private const string CleanupHelperArgument = "--cleanup-update-helper";
        private const string CleanupBackupArgument = "--cleanup-update-backup";
        private const string CleanupRequestArgument = "--cleanup-update-request";
        private const string HelperProcessArgument = "--update-helper-pid";
        private const string RequestHashVariable = "DFL_PT_UPDATE_REQUEST_SHA256";
        private static int readyReceiptWritten;

        internal static bool IsReplacementStartup(string[] args)
        {
            return HasArgument(args, CleanupRequestArgument) && HasArgument(args, HelperProcessArgument);
        }

        public static bool ShouldSkipStartupCheck(string[] args)
        {
            return !LauncherConstants.LauncherSelfUpdatesEnabled || HasArgument(args, SkipUpdateArgument) ||
                String.Equals(
                    Environment.GetEnvironmentVariable("DFLSN_LAUNCHER_SKIP_UPDATE"),
                    "1",
                    StringComparison.Ordinal);
        }

        public static int? TryRunApplyUpdate(string[] args)
        {
            string requestPath = ReadArgumentValue(args, ApplyUpdateArgument);
            if (requestPath == null)
            {
                return null;
            }
            if (!LauncherConstants.LauncherSelfUpdatesEnabled) return 1;
            try
            {
                ApplyUpdate(requestPath);
                return 0;
            }
            catch (Exception error)
            {
                MessageBox.Show(
                    "启动器更新替换失败。旧版本已尽可能保留。\r\n\r\n" + error.Message,
                    LauncherConstants.ProductName,
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);
                return 3;
            }
        }

        public static void ScheduleCleanup(string[] args)
        {
            if (!IsReplacementStartup(args) || Volatile.Read(ref readyReceiptWritten) != 0) return;
            string helperPath = ReadArgumentValue(args, CleanupHelperArgument);
            string backupPath = ReadArgumentValue(args, CleanupBackupArgument);
            string requestPath = ReadArgumentValue(args, CleanupRequestArgument);
            string helperPidText = ReadArgumentValue(args, HelperProcessArgument);
            int helperPid;
            if (helperPath == null || backupPath == null || requestPath == null ||
                !Int32.TryParse(helperPidText, NumberStyles.None, CultureInfo.InvariantCulture, out helperPid))
            {
                throw new InvalidOperationException("启动确认参数无效。");
            }

            string currentExecutable = GetCurrentExecutablePath();
            if (!IsStrictChildPath(helperPath, UpdatesDirectory) ||
                !IsStrictChildPath(requestPath, UpdatesDirectory) ||
                !IsExpectedBackupPath(backupPath, currentExecutable))
                throw new InvalidOperationException("启动确认路径无效。");

            string requestHash = Environment.GetEnvironmentVariable(RequestHashVariable);
            LauncherApplyUpdateRequest request = ReadRequest(requestPath, requestHash);
            if (!String.Equals(request.TargetPath, currentExecutable, StringComparison.OrdinalIgnoreCase) ||
                !String.Equals(request.HelperPath, helperPath, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("启动确认路径与更新请求不匹配。");
            LauncherUpdateFileSystem.RequireContent(currentExecutable, request.ExpectedNewSha256, request.ExpectedNewSize);
            LauncherUpdateFileSystem.RequireContent(backupPath, request.ExpectedCurrentSha256, -1);

            using (Process helper = Process.GetProcessById(helperPid))
            {
                if (!String.Equals(helper.MainModule.FileName, helperPath, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("启动确认进程与更新请求不匹配。");
            }
            if (Interlocked.CompareExchange(ref readyReceiptWritten, 1, 0) != 0) return;
            Environment.SetEnvironmentVariable(RequestHashVariable, null);
            using (FileStream stream = new FileStream(requestPath + ".ready", FileMode.CreateNew, FileAccess.Write, FileShare.None))
            using (StreamWriter writer = new StreamWriter(stream, new UTF8Encoding(false)))
                writer.Write(Process.GetCurrentProcess().Id.ToString(CultureInfo.InvariantCulture) + "|" + request.ExpectedNewSha256);

            Task.Run(delegate
            {
                try
                {
                    WaitForProcessExit(helperPid, 120000);
                    // Only the helper removes the backup, after validating our receipt.
                    if (File.Exists(backupPath)) return;
                    LauncherUpdateFileSystem.RequireContent(requestPath, requestHash, -1);
                    LauncherUpdateFileSystem.RequireContent(helperPath, request.ExpectedNewSha256, request.ExpectedNewSize);
                    TryDeleteFile(helperPath);
                    TryDeleteFile(requestPath);
                }
                catch (Exception) { /* Changed or locked files are retained. */ }
            });
        }

        public static bool CheckAtStartup()
        {
            if (!LauncherConstants.LauncherSelfUpdatesEnabled) return false;
            LauncherUpdateBootstrapWindow window = new LauncherUpdateBootstrapWindow();
            window.ShowDialog();
            return window.ShouldRestart;
        }

        internal static async Task<LauncherUpdateCheckResult> FindUpdateAsync(
            Version currentVersion,
            IProgress<LauncherUpdateProgress> progress)
        {
            if (!LauncherConstants.LauncherSelfUpdatesEnabled) return new LauncherUpdateCheckResult(null, false);
            Report(progress, "checking", "正在检查启动器更新…", -1, 0, 0, "GitHub / Gitee 双源");
            Task<LauncherUpdateManifest> github = TryFetchManifestAsync(
                new Uri(LauncherConstants.LauncherUpdateManifestGitHub));
            Task<LauncherUpdateManifest> gitee = TryFetchManifestAsync(
                new Uri(LauncherConstants.LauncherUpdateManifestGitee));
            LauncherUpdateManifest[] candidates = await Task.WhenAll(github, gitee);

            return SelectUpdate(currentVersion, candidates);
        }

        internal static LauncherUpdateCheckResult SelectUpdate(Version currentVersion, params LauncherUpdateManifest[] candidates)
        {
            LauncherUpdateManifest selected = null;
            foreach (LauncherUpdateManifest candidate in candidates)
            {
                if (candidate == null) continue;
                if (selected == null) selected = candidate;
                if (!candidate.Version.Equals(selected.Version) || candidate.Size != selected.Size ||
                    !String.Equals(candidate.Sha256, selected.Sha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("GitHub 与 Gitee 的启动器更新清单不一致，已停止更新。");
                if (candidate.SignatureVerified && !selected.SignatureVerified) selected = candidate;
            }
            bool available = selected != null && LauncherUpdatePolicy.IsNewer(selected.Version, currentVersion);
            return new LauncherUpdateCheckResult(available ? selected : null, selected != null);
        }

        internal static async Task<string> DownloadUpdateAsync(
            LauncherUpdateManifest manifest,
            IProgress<LauncherUpdateProgress> progress)
        {
            if (!LauncherConstants.LauncherSelfUpdatesEnabled) throw new InvalidOperationException("在线更新通道尚未配置。");
            string versionDirectory = Path.Combine(UpdatesDirectory, manifest.VersionText);
            LauncherUpdateFileSystem.EnsurePlainDirectory(versionDirectory);
            string cached = Path.Combine(versionDirectory, "launcher-" + manifest.Sha256 + ".exe");
            if (File.Exists(cached) && new FileInfo(cached).Length == manifest.Size
                && String.Equals(ComputeFileSha256(cached), manifest.Sha256, StringComparison.OrdinalIgnoreCase)) return cached;
            List<string> errors = new List<string>();
            for (int index = 0; index < manifest.Sources.Count; index++)
            {
                LauncherUpdateSource source = manifest.Sources[index];
                LauncherDownloadAttempt result = await DownloadFromSourceAsync(manifest, source, versionDirectory, progress);
                if (result.Succeeded)
                {
                    if (!File.Exists(cached)) { File.Move(result.Path, cached); }
                    else cached = result.Path; // Preserve an unknown/changed cache entry.
                    Report(progress, "verified", "启动器更新已通过 SHA-256 校验", 100,
                        manifest.Size, manifest.Size, result.Provider + " 下载完成");
                    return cached;
                }
                errors.Add(result.Provider + "：" + result.Error);
            }
            throw new InvalidOperationException(
                "GitHub 与 Gitee 均未能下载启动器更新。\r\n" + String.Join("\r\n", errors.ToArray()));
        }

        internal static void LaunchReplacement(string downloadedExecutable, LauncherUpdateManifest manifest)
        {
            string target = GetCurrentExecutablePath();
            string requestId = Guid.NewGuid().ToString("N");
            string requestPath = Path.Combine(UpdatesDirectory, "apply-" + requestId + ".json");
            LauncherUpdateFileSystem.EnsurePlainDirectory(UpdatesDirectory);

            LauncherApplyUpdateRequest request = new LauncherApplyUpdateRequest();
            request.SchemaVersion = 2;
            request.ManifestJson = manifest.RawJson;
            request.TargetPath = target;
            request.HelperPath = Path.GetFullPath(downloadedExecutable);
            request.OldProcessId = Process.GetCurrentProcess().Id;
            request.ExpectedCurrentSha256 = ComputeFileSha256(target);
            request.ExpectedNewSha256 = manifest.Sha256;
            request.ExpectedNewSize = manifest.Size;

            if (!IsStrictChildPath(request.HelperPath, UpdatesDirectory))
                throw new InvalidOperationException("更新程序不在指定缓存目录内。");
            // Hold the exact executable read-only through Process.Start, including cache hits.
            using (FileStream guard = File.OpenRead(request.HelperPath))
            {
                VerifyImages(request);
                byte[] bytes = Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(request));
                using (FileStream stream = new FileStream(requestPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    stream.Write(bytes, 0, bytes.Length);
                ProcessStartInfo startInfo = new ProcessStartInfo(request.HelperPath, ApplyUpdateArgument + " " + QuoteArgument(requestPath));
                startInfo.WorkingDirectory = Path.GetDirectoryName(request.HelperPath);
                startInfo.UseShellExecute = false;
                startInfo.CreateNoWindow = true;
                using (SHA256 sha = SHA256.Create())
                    startInfo.EnvironmentVariables[RequestHashVariable] =
                        BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", String.Empty).ToLowerInvariant();
                using (Process helper = Process.Start(startInfo))
                    if (helper == null) throw new InvalidOperationException("无法启动新版启动器替换程序。");
            }
        }

        private static string UpdatesDirectory
        {
            get { return Path.Combine(LauncherConstants.SettingsDirectory, "updates"); }
        }

        private static async Task<LauncherUpdateManifest> TryFetchManifestAsync(Uri uri)
        {
            string json;
            try
            {
                HttpWebRequest request = CreateRequest(uri, 6000, 6000);
                using (HttpWebResponse response = await GetResponseWithTimeoutAsync(request, 6000))
                {
                    if (response.StatusCode != HttpStatusCode.OK || !uri.Equals(response.ResponseUri) ||
                        !LauncherUpdatePolicy.IsTrustedDownloadUri(uri))
                        throw new InvalidOperationException("启动器更新清单来源发生变化。");
                    if (response.ContentLength > LauncherUpdateManifest.MaximumManifestBytes)
                        throw new InvalidOperationException("启动器更新清单超出大小限制。");
                    using (Stream stream = response.GetResponseStream())
                    using (MemoryStream memory = new MemoryStream())
                    {
                        byte[] buffer = new byte[8192];
                        while (true)
                        {
                            int read = await ReadWithTimeoutAsync(stream, buffer, request, 6000);
                            if (read <= 0)
                            {
                                break;
                            }
                            memory.Write(buffer, 0, read);
                            if (memory.Length > LauncherUpdateManifest.MaximumManifestBytes)
                                throw new InvalidOperationException("启动器更新清单超出大小限制。");
                        }
                        json = new UTF8Encoding(false, true).GetString(memory.ToArray());
                    }
                }
            }
            // Only transport failures allow the other mirror to stand alone.
            catch (WebException error)
            {
                if (error.Response != null) error.Response.Dispose();
                return null;
            }
            catch (TimeoutException) { return null; }
            catch (IOException) { return null; }
            return LauncherUpdateManifest.Parse(json);
        }

        private static void RequireDownloadUri(LauncherUpdateSource source, Uri uri)
        {
            if (LauncherUpdatePolicy.IsTrustedDownloadUri(uri) &&
                (source.Uri.Equals(uri) || (source.Provider == "github" &&
                    (uri.Host == "release-assets.githubusercontent.com" || uri.Host == "objects.githubusercontent.com"))))
                return;
            throw new InvalidOperationException("下载地址发生了不可信跳转。");
        }

        private static HttpWebResponse OpenDownload(LauncherUpdateSource source)
        {
            Uri uri = source.Uri;
            for (int hop = 0; hop <= 5; hop++)
            {
                RequireDownloadUri(source, uri);
                HttpWebRequest request = CreateRequest(uri, 12000, 20000);
                request.AutomaticDecompression = DecompressionMethods.None;
                HttpWebResponse response = (HttpWebResponse)request.GetResponse();
                if (response.StatusCode == HttpStatusCode.OK) return response;
                using (response)
                {
                    int code = (int)response.StatusCode;
                    if ((code != 301 && code != 302 && code != 303 && code != 307 && code != 308)
                        || !Uri.TryCreate(uri, response.Headers[HttpResponseHeader.Location], out uri))
                        throw new InvalidOperationException("下载源响应无效。");
                }
            }
            throw new InvalidOperationException("启动器更新下载重定向次数过多。");
        }

        internal static void CopyVerifiedDownload(LauncherUpdateManifest manifest, LauncherUpdateSource source,
            Uri responseUri, long contentLength, Stream input, string partPath, IProgress<LauncherUpdateProgress> progress)
        {
            if (!manifest.Sources.Contains(source)) throw new InvalidOperationException("下载源不在更新清单中。");
            RequireDownloadUri(source, responseUri);
            if (contentLength >= 0 && contentLength != manifest.Size)
                throw new InvalidOperationException("服务器返回的文件大小与清单不一致。");
            using (FileStream output = new FileStream(partPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                byte[] buffer = new byte[64 * 1024];
                long total = 0;
                int read;
                while ((read = input.Read(buffer, 0, buffer.Length)) > 0)
                {
                    total += read;
                    if (total > manifest.Size || total > LauncherUpdateManifest.MaximumExecutableBytes)
                        throw new InvalidOperationException("下载文件超过清单声明的大小。");
                    output.Write(buffer, 0, read);
                    Report(progress, "downloading", "正在下载启动器 " + manifest.VersionText + "…",
                        (int)Math.Min(99, total * 100L / manifest.Size), total, manifest.Size,
                        source.Provider.ToUpperInvariant() + " 源");
                }
                output.Flush(true);
            }
            LauncherUpdateFileSystem.RequireContent(partPath, manifest.Sha256, manifest.Size);
        }

        private static Task<LauncherDownloadAttempt> DownloadFromSourceAsync(
            LauncherUpdateManifest manifest,
            LauncherUpdateSource source,
            string versionDirectory,
            IProgress<LauncherUpdateProgress> progress)
        {
            return Task.Run(delegate
            {
                string partPath = Path.Combine(
                    versionDirectory,
                    "launcher-" + source.Provider + "-" + Guid.NewGuid().ToString("N") + ".part");
                try
                {
                    Report(progress, "downloading", "正在下载启动器 " + manifest.VersionText + "…",
                        0, 0, manifest.Size, source.Provider.ToUpperInvariant() + " 源");
                    using (HttpWebResponse response = OpenDownload(source))
                    using (Stream input = response.GetResponseStream())
                        CopyVerifiedDownload(manifest, source, response.ResponseUri, response.ContentLength,
                            input, partPath, progress);
                    string executablePath = Path.Combine(
                        versionDirectory,
                        "DFL-PT-WEBUI-Launcher-" + manifest.VersionText + "-" +
                        Guid.NewGuid().ToString("N") + ".exe");
                    File.Move(partPath, executablePath);
                    return LauncherDownloadAttempt.Success(source.Provider, executablePath);
                }
                catch (Exception error)
                {
                    TryDeleteFile(partPath);
                    return LauncherDownloadAttempt.Failure(source.Provider, error.Message);
                }
            });
        }

        private static LauncherApplyUpdateRequest ReadRequest(string path, string expectedHash)
        {
            if (!IsStrictChildPath(path, UpdatesDirectory) || !File.Exists(path) || !IsSha256(expectedHash)
                || new FileInfo(path).Length > LauncherUpdateManifest.MaximumManifestBytes * 8)
                throw new InvalidOperationException("启动器更新请求路径或摘要无效。");
            LauncherApplyUpdateRequest request;
            using (FileStream guard = File.OpenRead(path))
            {
                LauncherUpdateFileSystem.RequireContent(path, expectedHash, -1);
                request = new JavaScriptSerializer().Deserialize<LauncherApplyUpdateRequest>(
                    File.ReadAllText(path, new UTF8Encoding(false, true)));
            }
            if (request == null || request.SchemaVersion != 2 || request.OldProcessId <= 0 ||
                !IsSha256(request.ExpectedCurrentSha256) || !IsSha256(request.ExpectedNewSha256))
                throw new InvalidOperationException("启动器更新请求内容无效。");
            request.TargetPath = Path.GetFullPath(request.TargetPath);
            request.HelperPath = Path.GetFullPath(request.HelperPath);
            if (!IsStrictChildPath(request.HelperPath, UpdatesDirectory) ||
                String.Equals(request.TargetPath, request.HelperPath, StringComparison.OrdinalIgnoreCase) ||
                !String.Equals(Path.GetExtension(request.TargetPath), ".exe", StringComparison.OrdinalIgnoreCase) ||
                !String.Equals(Path.GetExtension(request.HelperPath), ".exe", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("启动器更新目标或替换程序不安全。");
            return request;
        }

        private static void VerifyImages(LauncherApplyUpdateRequest request)
        {
            LauncherUpdateManifest manifest = LauncherUpdateManifest.Parse(request.ManifestJson);
            if (manifest.Size != request.ExpectedNewSize || manifest.Sha256 != request.ExpectedNewSha256)
                throw new InvalidOperationException("启动器更新请求与清单不一致。");
            LauncherUpdateFileSystem.RequireContent(request.HelperPath, manifest.Sha256, manifest.Size);
            LauncherUpdateFileSystem.RequireContent(request.TargetPath, request.ExpectedCurrentSha256, -1);
            if (FileVersionInfo.GetVersionInfo(request.HelperPath).ProductName != LauncherConstants.ProductName ||
                FileVersionInfo.GetVersionInfo(request.TargetPath).ProductName != LauncherConstants.ProductName ||
                !manifest.Version.Equals(LauncherUpdatePolicy.NormalizeVersion(AssemblyName.GetAssemblyName(request.HelperPath).Version)) ||
                !LauncherUpdatePolicy.IsNewer(manifest.Version, AssemblyName.GetAssemblyName(request.TargetPath).Version))
                throw new InvalidOperationException("启动器产品或版本与清单不匹配。");
        }

        private static Process StartVerified(string path, string hash, long length, string args, string requestHash)
        {
            using (FileStream guard = File.OpenRead(path))
            {
                LauncherUpdateFileSystem.RequireContent(path, hash, length);
                ProcessStartInfo start = new ProcessStartInfo(path, args);
                start.WorkingDirectory = Path.GetDirectoryName(path);
                start.UseShellExecute = false;
                start.CreateNoWindow = true;
                if (requestHash != null) start.EnvironmentVariables[RequestHashVariable] = requestHash;
                else start.EnvironmentVariables.Remove(RequestHashVariable);
                Process child = Process.Start(start);
                if (child == null) throw new InvalidOperationException("无法重新启动启动器。");
                return child;
            }
        }

        private static void ApplyUpdate(string requestPath)
        {
            string requestFullPath = Path.GetFullPath(requestPath);
            string requestHash = Environment.GetEnvironmentVariable(RequestHashVariable);
            Environment.SetEnvironmentVariable(RequestHashVariable, null);
            LauncherApplyUpdateRequest request = ReadRequest(requestFullPath, requestHash);
            if (!String.Equals(request.HelperPath, GetCurrentExecutablePath(), StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("更新程序路径与请求不一致。");
            VerifyImages(request);
            WaitForProcessExit(request.OldProcessId, 120000);
            string token = Guid.NewGuid().ToString("N");
            string stagingPath = request.TargetPath + ".updating-" + token + ".tmp";
            string backupPath = request.TargetPath + ".previous-" + token + ".exe";
            string readyPath = requestFullPath + ".ready";
            bool replaced = false;
            Process replacement = null;
            try
            {
                LauncherUpdateFileSystem.RequireContent(requestFullPath, requestHash, -1);
                if (File.Exists(readyPath)) throw new InvalidOperationException("已存在启动确认记录。");
                File.Copy(request.HelperPath, stagingPath, false);
                LauncherUpdateFileSystem.ReplaceWithBackup(stagingPath, request.TargetPath, backupPath,
                    request.ExpectedCurrentSha256, request.ExpectedNewSha256, request.ExpectedNewSize);
                replaced = true;
                LauncherUpdateFileSystem.RequireContent(backupPath, request.ExpectedCurrentSha256, -1);
                string args = BuildCleanupArguments(request.HelperPath, backupPath, requestFullPath, Process.GetCurrentProcess().Id);
                replacement = StartVerified(request.TargetPath, request.ExpectedNewSha256, request.ExpectedNewSize, args, requestHash);
                string expectedReady = replacement.Id.ToString(CultureInfo.InvariantCulture) + "|" + request.ExpectedNewSha256;
                Stopwatch timer = Stopwatch.StartNew();
                while (!replacement.HasExited && timer.ElapsedMilliseconds < 60000)
                {
                    if (File.Exists(readyPath) && new FileInfo(readyPath).Length < 256)
                    {
                        try
                        {
                            LauncherUpdateFileSystem.RequirePlainPath(readyPath);
                            if (File.ReadAllText(readyPath, Encoding.UTF8) == expectedReady && !replacement.HasExited)
                            {
                                LauncherUpdateFileSystem.RequireContent(request.TargetPath, request.ExpectedNewSha256, request.ExpectedNewSize);
                                LauncherUpdateFileSystem.RequireContent(backupPath, request.ExpectedCurrentSha256, -1);
                                TryDeleteFile(backupPath);
                                TryDeleteFile(readyPath);
                                return;
                            }
                        }
                        catch (IOException) { /* The new process may still have the receipt open. */ }
                    }
                    Thread.Sleep(100);
                }
                throw new InvalidOperationException("新版启动器未完成界面启动。");
            }
            catch
            {
                if (replacement != null && !replacement.HasExited)
                {
                    try { replacement.Kill(); }
                    catch (InvalidOperationException) { if (!replacement.HasExited) throw; }
                    if (!replacement.WaitForExit(5000))
                        throw new InvalidOperationException("新版启动器未能退出，已保留备份。");
                }
                if (replaced)
                    LauncherUpdateFileSystem.RestoreBackup(request.TargetPath, backupPath,
                        request.ExpectedCurrentSha256, request.ExpectedNewSha256);
                // Never launch the failed image or a target re-read from a mutable request.
                using (StartVerified(request.TargetPath, request.ExpectedCurrentSha256, -1, SkipUpdateArgument, null)) { }
                throw;
            }
            finally
            {
                if (replacement != null) replacement.Dispose();
                TryDeleteFile(stagingPath);
            }
        }

        private static string BuildCleanupArguments(
            string helperPath,
            string backupPath,
            string requestPath,
            int helperPid)
        {
            return SkipUpdateArgument + " " +
                CleanupHelperArgument + " " + QuoteArgument(helperPath) + " " +
                CleanupBackupArgument + " " + QuoteArgument(backupPath) + " " +
                CleanupRequestArgument + " " + QuoteArgument(requestPath) + " " +
                HelperProcessArgument + " " + helperPid.ToString(CultureInfo.InvariantCulture);
        }

        private static HttpWebRequest CreateRequest(Uri uri, int timeout, int readWriteTimeout)
        {
            HttpWebRequest request = (HttpWebRequest)WebRequest.Create(uri);
            request.AllowAutoRedirect = false;
            request.AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate;
            request.Timeout = timeout;
            request.ReadWriteTimeout = readWriteTimeout;
            request.UserAgent = "DFL-PT-WEBUI-Launcher/" +
                Assembly.GetExecutingAssembly().GetName().Version.ToString(3);
            request.Headers[HttpRequestHeader.CacheControl] = "no-cache";
            return request;
        }

        private static async Task<HttpWebResponse> GetResponseWithTimeoutAsync(
            HttpWebRequest request,
            int timeout)
        {
            Task<WebResponse> responseTask = request.GetResponseAsync();
            Task completed = await Task.WhenAny(responseTask, Task.Delay(timeout));
            if (!Object.ReferenceEquals(completed, responseTask))
            {
                request.Abort();
                throw new TimeoutException("检查启动器更新超时。");
            }
            return (HttpWebResponse)await responseTask;
        }

        private static async Task<int> ReadWithTimeoutAsync(
            Stream stream,
            byte[] buffer,
            HttpWebRequest request,
            int timeout)
        {
            Task<int> readTask = stream.ReadAsync(buffer, 0, buffer.Length);
            Task completed = await Task.WhenAny(readTask, Task.Delay(timeout));
            if (!Object.ReferenceEquals(completed, readTask))
            {
                request.Abort();
                throw new TimeoutException("读取启动器更新清单超时。");
            }
            return await readTask;
        }

        private static void WaitForProcessExit(int processId, int timeout)
        {
            try
            {
                using (Process process = Process.GetProcessById(processId))
                {
                    if (!process.WaitForExit(timeout))
                    {
                        throw new TimeoutException("等待旧启动器退出超时。");
                    }
                }
            }
            catch (ArgumentException)
            {
            }
        }

        private static string ComputeFileSha256(string path)
        {
            return LauncherUpdateFileSystem.ComputeFileSha256(path);
        }

        private static bool IsSha256(string value)
        {
            if (String.IsNullOrWhiteSpace(value) || value.Length != 64)
            {
                return false;
            }
            for (int index = 0; index < value.Length; index++)
            {
                char character = Char.ToLowerInvariant(value[index]);
                if (!((character >= '0' && character <= '9') ||
                      (character >= 'a' && character <= 'f')))
                {
                    return false;
                }
            }
            return true;
        }

        private static bool IsStrictChildPath(string candidate, string parent)
        {
            try
            {
                string candidateFull = Path.GetFullPath(candidate)
                    .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                string parentFull = Path.GetFullPath(parent)
                    .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                return !String.Equals(candidateFull, parentFull, StringComparison.OrdinalIgnoreCase) &&
                    candidateFull.StartsWith(
                        parentFull + Path.DirectorySeparatorChar,
                        StringComparison.OrdinalIgnoreCase);
            }
            catch
            {
                return false;
            }
        }

        private static bool IsExpectedBackupPath(string backupPath, string currentExecutable)
        {
            try
            {
                string backupFull = Path.GetFullPath(backupPath);
                string currentFull = Path.GetFullPath(currentExecutable);
                string prefix = currentFull + ".previous-";
                return backupFull.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) &&
                    backupFull.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) &&
                    String.Equals(
                        Path.GetDirectoryName(backupFull),
                        Path.GetDirectoryName(currentFull),
                        StringComparison.OrdinalIgnoreCase);
            }
            catch
            {
                return false;
            }
        }

        private static string GetCurrentExecutablePath()
        {
            return Path.GetFullPath(Assembly.GetExecutingAssembly().Location);
        }

        private static string ReadArgumentValue(string[] args, string name)
        {
            if (args == null)
            {
                return null;
            }
            for (int index = 0; index < args.Length; index++)
            {
                if (String.Equals(args[index], name, StringComparison.OrdinalIgnoreCase))
                {
                    return index + 1 < args.Length ? args[index + 1] : String.Empty;
                }
            }
            return null;
        }

        private static bool HasArgument(string[] args, string name)
        {
            if (args == null)
            {
                return false;
            }
            for (int index = 0; index < args.Length; index++)
            {
                if (String.Equals(args[index], name, StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
            return false;
        }

        private static string QuoteArgument(string value)
        {
            if (value.IndexOf('\"') >= 0)
            {
                throw new InvalidOperationException("启动器更新路径包含无效字符。");
            }
            return "\"" + value + "\"";
        }

        private static void TryDeleteFile(string path)
        {
            try
            {
                if (!String.IsNullOrWhiteSpace(path) && File.Exists(path))
                {
                    File.Delete(path);
                }
            }
            catch
            {
            }
        }

        private static void Report(
            IProgress<LauncherUpdateProgress> progress,
            string stage,
            string message,
            int percent,
            long downloaded,
            long total,
            string detail)
        {
            if (progress != null)
            {
                progress.Report(new LauncherUpdateProgress(
                    stage, message, percent, downloaded, total, detail));
            }
        }
    }

    internal sealed class LauncherApplyUpdateRequest
    {
        public int SchemaVersion { get; set; }
        public string ManifestJson { get; set; }
        public string TargetPath { get; set; }
        public string HelperPath { get; set; }
        public int OldProcessId { get; set; }
        public string ExpectedCurrentSha256 { get; set; }
        public string ExpectedNewSha256 { get; set; }
        public long ExpectedNewSize { get; set; }
    }

    internal sealed class LauncherDownloadAttempt
    {
        public bool Succeeded { get; private set; }
        public string Provider { get; private set; }
        public string Path { get; private set; }
        public string Error { get; private set; }

        public static LauncherDownloadAttempt Success(string provider, string path)
        {
            return new LauncherDownloadAttempt
            {
                Succeeded = true,
                Provider = provider,
                Path = path,
                Error = String.Empty
            };
        }

        public static LauncherDownloadAttempt Failure(string provider, string error)
        {
            return new LauncherDownloadAttempt
            {
                Succeeded = false,
                Provider = provider,
                Error = error,
                Path = String.Empty
            };
        }
    }

    internal sealed class LauncherUpdateCheckResult
    {
        public LauncherUpdateManifest Manifest { get; private set; }
        public bool ReachedSource { get; private set; }

        public LauncherUpdateCheckResult(LauncherUpdateManifest manifest, bool reachedSource)
        {
            Manifest = manifest;
            ReachedSource = reachedSource;
        }
    }

    internal sealed class LauncherUpdateProgress
    {
        public string Stage { get; private set; }
        public string Message { get; private set; }
        public int Percent { get; private set; }
        public long Downloaded { get; private set; }
        public long Total { get; private set; }
        public string Detail { get; private set; }

        public LauncherUpdateProgress(
            string stage,
            string message,
            int percent,
            long downloaded,
            long total,
            string detail)
        {
            Stage = stage;
            Message = message;
            Percent = percent;
            Downloaded = downloaded;
            Total = total;
            Detail = detail;
        }
    }

    internal sealed class LauncherUpdateBootstrapWindow : Window
    {
        private readonly TextBlock status;
        private readonly TextBlock detail;
        private readonly ProgressBar progress;
        private readonly Button retry;
        private readonly Button continueButton;
        private bool busy;
        private bool started;

        public bool ShouldRestart { get; private set; }

        public LauncherUpdateBootstrapWindow()
        {
            Title = LauncherConstants.ProductName;
            Width = 620;
            Height = 360;
            MinWidth = 620;
            MinHeight = 360;
            MaxWidth = 620;
            MaxHeight = 360;
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            WindowStyle = WindowStyle.None;
            ResizeMode = ResizeMode.NoResize;
            Background = new SolidColorBrush(Color.FromRgb(8, 12, 18));
            ShowInTaskbar = true;

            Grid root = new Grid();
            root.Margin = new Thickness(34);
            root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            Content = root;

            StackPanel heading = new StackPanel();
            TextBlock eyebrow = new TextBlock();
            eyebrow.Text = "DEEPFACELABSN · LAUNCHER UPDATE";
            eyebrow.FontSize = 11;
            eyebrow.FontWeight = FontWeights.SemiBold;
            eyebrow.Foreground = new SolidColorBrush(Color.FromRgb(71, 205, 171));
            heading.Children.Add(eyebrow);

            TextBlock title = new TextBlock();
            title.Text = "正在检查启动器更新";
            title.FontSize = 25;
            title.FontWeight = FontWeights.SemiBold;
            title.Foreground = Brushes.White;
            title.Margin = new Thickness(0, 12, 0, 8);
            heading.Children.Add(title);

            TextBlock intro = new TextBlock();
            intro.Text = "启动器更新独立于项目源码。下载完成后会校验 SHA-256，安全替换并自动重新打开。";
            intro.FontSize = 13;
            intro.LineHeight = 20;
            intro.TextWrapping = TextWrapping.Wrap;
            intro.Foreground = new SolidColorBrush(Color.FromRgb(155, 173, 194));
            heading.Children.Add(intro);
            root.Children.Add(heading);

            Border card = new Border();
            card.Margin = new Thickness(0, 24, 0, 20);
            card.Padding = new Thickness(20);
            card.CornerRadius = new CornerRadius(12);
            card.Background = new SolidColorBrush(Color.FromRgb(14, 21, 31));
            card.BorderBrush = new SolidColorBrush(Color.FromRgb(31, 45, 61));
            card.BorderThickness = new Thickness(1);
            Grid.SetRow(card, 1);
            root.Children.Add(card);

            StackPanel cardContent = new StackPanel();
            card.Child = cardContent;
            status = new TextBlock();
            status.Text = "正在连接 GitHub 与 Gitee…";
            status.FontSize = 15;
            status.FontWeight = FontWeights.SemiBold;
            status.Foreground = Brushes.White;
            status.TextWrapping = TextWrapping.Wrap;
            cardContent.Children.Add(status);

            progress = new ProgressBar();
            progress.Height = 7;
            progress.Margin = new Thickness(0, 18, 0, 14);
            progress.Minimum = 0;
            progress.Maximum = 100;
            progress.IsIndeterminate = true;
            progress.Foreground = new SolidColorBrush(Color.FromRgb(71, 205, 171));
            progress.Background = new SolidColorBrush(Color.FromRgb(25, 37, 51));
            cardContent.Children.Add(progress);

            detail = new TextBlock();
            detail.Text = "双源并行检查，不会影响项目源码和用户配置";
            detail.FontSize = 12;
            detail.Foreground = new SolidColorBrush(Color.FromRgb(122, 143, 165));
            detail.TextWrapping = TextWrapping.Wrap;
            cardContent.Children.Add(detail);

            Grid actions = new Grid();
            actions.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            actions.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            actions.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            Grid.SetRow(actions, 2);
            root.Children.Add(actions);

            TextBlock assurance = new TextBlock();
            assurance.Text = "HTTPS · SHA-256 · 安全回滚";
            assurance.FontSize = 11;
            assurance.VerticalAlignment = VerticalAlignment.Center;
            assurance.Foreground = new SolidColorBrush(Color.FromRgb(92, 112, 134));
            actions.Children.Add(assurance);

            retry = CreateButton("重试", true);
            retry.Visibility = Visibility.Collapsed;
            retry.Margin = new Thickness(8, 0, 0, 0);
            retry.Click += delegate { BeginAttempt(); };
            Grid.SetColumn(retry, 1);
            actions.Children.Add(retry);

            continueButton = CreateButton("继续使用当前版本", false);
            continueButton.Visibility = Visibility.Collapsed;
            continueButton.Margin = new Thickness(8, 0, 0, 0);
            continueButton.Click += delegate
            {
                if (!busy)
                {
                    DialogResult = true;
                }
            };
            Grid.SetColumn(continueButton, 2);
            actions.Children.Add(continueButton);

            MouseLeftButtonDown += delegate(object sender, MouseButtonEventArgs args)
            {
                if (args.ButtonState == MouseButtonState.Pressed)
                {
                    try { DragMove(); } catch { }
                }
            };
            Closing += OnClosing;
            Loaded += delegate
            {
                if (!started)
                {
                    started = true;
                    BeginAttempt();
                }
            };
        }

        private async void BeginAttempt()
        {
            if (busy)
            {
                return;
            }
            busy = true;
            retry.Visibility = Visibility.Collapsed;
            continueButton.Visibility = Visibility.Collapsed;
            status.Foreground = Brushes.White;
            progress.IsIndeterminate = true;
            Progress<LauncherUpdateProgress> reporter =
                new Progress<LauncherUpdateProgress>(OnProgress);
            try
            {
                Version current = Assembly.GetExecutingAssembly().GetName().Version;
                LauncherUpdateCheckResult check = await LauncherSelfUpdater.FindUpdateAsync(current, reporter);
                LauncherUpdateManifest manifest = check.Manifest;
                if (manifest == null)
                {
                    status.Text = check.ReachedSource
                        ? "启动器已是最新版本"
                        : "暂时未连接到更新源";
                    detail.Text = check.ReachedSource
                        ? "正在进入启动器…"
                        : "不影响本次使用，正在继续启动…";
                    progress.IsIndeterminate = false;
                    progress.Value = 100;
                    await Task.Delay(180);
                    busy = false;
                    DialogResult = true;
                    return;
                }

                status.Text = "发现启动器 " + manifest.VersionText;
                detail.Text = "正在选择可用下载线路；失败自动切换，已验证文件直接复用";
                string downloaded = await LauncherSelfUpdater.DownloadUpdateAsync(manifest, reporter);
                status.Text = "正在切换到新版启动器…";
                detail.Text = "当前窗口将关闭，新版会自动继续启动";
                LauncherSelfUpdater.LaunchReplacement(downloaded, manifest);
                ShouldRestart = true;
                busy = false;
                DialogResult = true;
            }
            catch (Exception error)
            {
                busy = false;
                status.Text = "暂时无法更新启动器";
                status.Foreground = new SolidColorBrush(Color.FromRgb(255, 118, 118));
                detail.Text = error.Message;
                progress.IsIndeterminate = false;
                progress.Value = 0;
                retry.Visibility = Visibility.Visible;
                continueButton.Visibility = Visibility.Visible;
            }
        }

        private void OnProgress(LauncherUpdateProgress value)
        {
            status.Text = value.Message;
            detail.Text = value.Detail;
            if (value.Percent >= 0)
            {
                progress.IsIndeterminate = false;
                progress.Value = Math.Max(0, Math.Min(100, value.Percent));
            }
            else
            {
                progress.IsIndeterminate = true;
            }
            if (value.Downloaded > 0)
            {
                detail.Text = value.Detail + " · " + FormatBytes(value.Downloaded) +
                    (value.Total > 0 ? " / " + FormatBytes(value.Total) : String.Empty);
            }
        }

        private void OnClosing(object sender, CancelEventArgs args)
        {
            if (busy)
            {
                args.Cancel = true;
            }
        }

        private static Button CreateButton(string text, bool primary)
        {
            Button button = new Button();
            button.Content = text;
            button.MinWidth = 88;
            button.Height = 36;
            button.Padding = new Thickness(16, 0, 16, 0);
            button.FontSize = 13;
            button.FontWeight = FontWeights.SemiBold;
            button.BorderThickness = new Thickness(1);
            button.Foreground = primary
                ? new SolidColorBrush(Color.FromRgb(7, 24, 22))
                : new SolidColorBrush(Color.FromRgb(196, 209, 223));
            button.Background = primary
                ? new SolidColorBrush(Color.FromRgb(71, 205, 171))
                : new SolidColorBrush(Color.FromRgb(19, 29, 42));
            button.BorderBrush = primary
                ? new SolidColorBrush(Color.FromRgb(71, 205, 171))
                : new SolidColorBrush(Color.FromRgb(46, 64, 83));
            return button;
        }

        private static string FormatBytes(long value)
        {
            if (value >= 1024L * 1024L)
            {
                return (value / (1024d * 1024d)).ToString("0.0", CultureInfo.InvariantCulture) + " MB";
            }
            return (value / 1024d).ToString("0.0", CultureInfo.InvariantCulture) + " KB";
        }
    }
}
