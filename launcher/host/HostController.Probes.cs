using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using Forms = System.Windows.Forms;

namespace DflPtWebUi.Launcher
{
    internal sealed partial class HostController
    {
        private static async Task<string> ReadVersionQuietlyAsync(string executable, string arguments)
        {
            if (!File.Exists(executable))
            {
                return null;
            }
            return await Task.Run(delegate
            {
                try
                {
                    ProcessStartInfo startInfo = new ProcessStartInfo(executable, arguments);
                    startInfo.UseShellExecute = false;
                    startInfo.CreateNoWindow = true;
                    startInfo.RedirectStandardOutput = true;
                    startInfo.RedirectStandardError = true;
                    using (Process process = Process.Start(startInfo))
                    {
                        string output = process.StandardOutput.ReadToEnd();
                        string error = process.StandardError.ReadToEnd();
                        process.WaitForExit(5000);
                        string value = String.IsNullOrWhiteSpace(output) ? error : output;
                        return String.IsNullOrWhiteSpace(value) ? null : value.Trim();
                    }
                }
                catch
                {
                    return null;
                }
            });
        }

        private static int CountDlls(string directory)
        {
            try
            {
                return Directory.Exists(directory)
                    ? Directory.GetFiles(directory, "*.dll", SearchOption.AllDirectories).Length
                    : 0;
            }
            catch
            {
                return 0;
            }
        }

        private static string FindFile(string directory, string fileName)
        {
            try
            {
                if (!Directory.Exists(directory))
                {
                    return null;
                }
                string[] matches = Directory.GetFiles(directory, fileName, SearchOption.AllDirectories);
                return matches.Length == 0 ? null : matches[0];
            }
            catch
            {
                return null;
            }
        }

        private static async Task<bool> IsUrlOnlineAsync(string url)
        {
            return await Task.Run(delegate
            {
                try
                {
                    HttpWebRequest request = (HttpWebRequest)WebRequest.Create(url);
                    request.Method = "GET";
                    request.Timeout = 800;
                    request.ReadWriteTimeout = 800;
                    request.Proxy = null;
                    using (HttpWebResponse response = (HttpWebResponse)request.GetResponse())
                    {
                        return (int)response.StatusCode >= 200 && (int)response.StatusCode < 500;
                    }
                }
                catch
                {
                    return false;
                }
            });
        }

        private static async Task<bool> IsOwnedRuntimeOnlineAsync(string projectRoot)
        {
            return await Task.Run(delegate
            {
                try
                {
                    HttpWebRequest request = (HttpWebRequest)WebRequest.Create(LauncherConstants.RuntimeHealthUrl);
                    request.Timeout = 1500;
                    request.ReadWriteTimeout = 1500;
                    request.AllowAutoRedirect = false;
                    request.Proxy = null;
                    Stopwatch elapsed = Stopwatch.StartNew();
                    using (HttpWebResponse response = (HttpWebResponse)request.GetResponse())
                    using (Stream stream = response.GetResponseStream())
                    using (MemoryStream body = new MemoryStream())
                    {
                        if (response.StatusCode != HttpStatusCode.OK) return false;
                        byte[] buffer = new byte[4096];
                        int count;
                        while ((count = stream.Read(buffer, 0, buffer.Length)) > 0)
                        {
                            if (body.Length + count > RuntimeServiceIdentity.MaxHealthBytes
                                || elapsed.ElapsedMilliseconds > 2500) return false;
                            body.Write(buffer, 0, count);
                        }
                        return RuntimeServiceIdentity.Matches(
                            System.Text.Encoding.UTF8.GetString(body.ToArray()), projectRoot);
                    }
                }
                catch { return false; }
            });
        }

        private static async Task<bool> AreWebUiServicesOnlineAsync(string projectRoot)
        {
            Task<bool> web = IsUrlOnlineAsync(LauncherConstants.WebUiUrl);
            Task<bool> runtime = IsOwnedRuntimeOnlineAsync(projectRoot);
            await Task.WhenAll(web, runtime);
            return web.Result && runtime.Result;
        }

        internal static int? TryReadManagedWebUiPid(string projectRoot)
        {
            try
            {
                string runtimeRoot = Path.Combine(projectRoot, "webui", ".runtime");
                string pidPath = Path.Combine(runtimeRoot, "local-manager.pid");
                string statusPath = Path.Combine(runtimeRoot, "local-manager.status.json");
                int pid;
                if (!File.Exists(pidPath)
                    || !Int32.TryParse(File.ReadAllText(pidPath).Trim(), out pid)
                    || pid <= 0
                    || !File.Exists(statusPath))
                {
                    return null;
                }

                JavaScriptSerializer serializer = new JavaScriptSerializer();
                Dictionary<string, object> status = serializer.Deserialize<Dictionary<string, object>>(
                    File.ReadAllText(statusPath));
                if (status == null || !status.ContainsKey("projectRoot")
                    || !RuntimeServiceIdentity.SameProjectPath(Convert.ToString(status["projectRoot"]), projectRoot))
                    return null;
                int supervisorPid = status != null && status.ContainsKey("supervisorPid")
                    ? Convert.ToInt32(status["supervisorPid"])
                    : 0;
                string state = status != null && status.ContainsKey("state")
                    ? Convert.ToString(status["state"])
                    : null;
                if (supervisorPid != pid || !String.Equals(state, "running", StringComparison.OrdinalIgnoreCase))
                {
                    return null;
                }

                using (Process process = Process.GetProcessById(pid))
                {
                    if (process.HasExited || !RuntimeServiceIdentity.SameProjectPath(
                        process.MainModule.FileName, Path.Combine(projectRoot, "_internal", "node", "bin", "node.exe")))
                    {
                        return null;
                    }
                }
                return pid;
            }
            catch
            {
                return null;
            }
        }
    }
}
