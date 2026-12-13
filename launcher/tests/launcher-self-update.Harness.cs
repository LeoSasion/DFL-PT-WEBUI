using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Threading;

[assembly: AssemblyProduct("DFL-PT-WEBUI Launcher")]
#if OLD_BUILD
[assembly: AssemblyVersion("0.2.0.0")]
#else
[assembly: AssemblyVersion("0.2.1.0")]
#endif

namespace DflPtWebUi.Launcher {
#if !PRODUCTION_POLICY
    internal static class LauncherConstants {
        public const string ProductName = "DFL-PT-WEBUI Launcher";
        public static readonly bool LauncherSelfUpdatesEnabled = true;
        public static string SettingsDirectory { get { return Environment.GetEnvironmentVariable("DFL_UPDATE_TEST_SETTINGS"); } }
        public const string LauncherUpdateManifestGitHub = "https://raw.githubusercontent.com/LeoSasion/DFL-PT-WEBUI/launcher-updates/launcher-update.json";
        public const string LauncherUpdateManifestGitee = "https://gitee.com/LeoSasion/DFL-PT-WEBUI/raw/launcher-updates/launcher-update.json";
    }
#endif
    static class UpdateHarness {
        static void Note(string name, string text)
        {
            string target = Path.Combine(LauncherConstants.SettingsDirectory, name);
            File.WriteAllText(target + ".tmp", text);
            File.Move(target + ".tmp", target);
        }

        static int Offline(string[] args)
        {
            string variant = args[1];
            string json = File.ReadAllText(args[2]);
            LauncherUpdateManifest manifest = LauncherUpdateManifest.Parse(json);
            if (variant.StartsWith("mirror-"))
            {
                LauncherUpdateManifest other = args.Length > 3 ? LauncherUpdateManifest.Parse(File.ReadAllText(args[3])) : null;
                LauncherUpdateCheckResult check = LauncherSelfUpdater.SelectUpdate(new Version("0.2.0"), manifest, other);
                return check.ReachedSource && check.Manifest != null ? 0 : 12;
            }
            LauncherUpdateSource source = manifest.Sources[0];
            Uri final = source.Uri;
            long size = manifest.Size;
            byte[] data = File.ReadAllBytes(Assembly.GetExecutingAssembly().Location);
            if (variant == "truncated") Array.Resize(ref data, data.Length - 1);
            if (variant == "oversized") Array.Resize(ref data, data.Length + 1);
            if (variant == "wrong-digest") data[0] ^= 1;
            if (variant == "wrong-length") size = 0;
            if (variant == "chunked") size = -1;
            if (variant == "bad-redirect") final = new Uri("https://github.com/other/releases/download/v1/file.exe");
            if (variant == "foreign-cdn") final = new Uri("https://example.invalid/asset");
            if (variant == "cdn") final = new Uri("https://release-assets.githubusercontent.com/asset");
            using (MemoryStream input = new MemoryStream(data))
                LauncherSelfUpdater.CopyVerifiedDownload(manifest, source, final, size, input, args[3], null);
            return 0;
        }

        [STAThread]
        static int Main(string[] args)
        {
            try
            {
                if (args[0] == "--check-policy")
                {
                    Environment.SetEnvironmentVariable("DFLSN_LAUNCHER_SKIP_UPDATE", null);
                    if (LauncherConstants.LauncherSelfUpdatesEnabled ||
                        !LauncherSelfUpdater.ShouldSkipStartupCheck(new string[0])) return 20;
                    if (LauncherSelfUpdater.CheckAtStartup()) return 21;
                    return LauncherSelfUpdater.TryRunApplyUpdate(new[] { "--apply-update", "unused.json" }) == 1 ? 0 : 22;
                }
                if (args[0] == "--offline") return Offline(args);
                // Optional manual download probe. Pester uses only local bytes.
                if (args[0] == "--download")
                {
                    var candidate = LauncherUpdateManifest.Parse(File.ReadAllText(args[1]));
                    string first = LauncherSelfUpdater.DownloadUpdateAsync(candidate, null).GetAwaiter().GetResult();
                    string second = LauncherSelfUpdater.DownloadUpdateAsync(candidate, null).GetAwaiter().GetResult();
                    if (first != second) return 10;
                    Console.WriteLine(first);
                    return 0;
                }
                if (args[0] == "--begin")
                {
                    LauncherSelfUpdater.LaunchReplacement(args[1], LauncherUpdateManifest.Parse(File.ReadAllText(args[2])));
                    return 0;
                }
                if (args[0] == "--apply-update")
                {
                    try
                    {
                        typeof(LauncherSelfUpdater).GetMethod("ApplyUpdate",BindingFlags.Static|BindingFlags.NonPublic)
                            .Invoke(null, new object[] { args[1] });
                        Note("result", "ok");
                        return 0;
                    }
                    catch (Exception error)
                    {
                        Note("result", error.ToString());
                        return 7;
                    }
                }
                if (args[0] != "--skip-update-once") return 13;
                if (!LauncherSelfUpdater.IsReplacementStartup(args))
                {
                    Note("restarted", LauncherUpdateFileSystem.ComputeFileSha256(Assembly.GetExecutingAssembly().Location));
                    return 0;
                }
                Note("started", LauncherUpdateFileSystem.ComputeFileSha256(Assembly.GetExecutingAssembly().Location));
                string mode = Environment.GetEnvironmentVariable("DFL_UPDATE_TEST_MODE");
                if (mode == "failed-start") return 8;
                if (mode == "bad-receipt")
                {
                    string request = args[Array.IndexOf(args, "--cleanup-update-request") + 1];
                    File.WriteAllText(request + ".ready", "wrong-pid|wrong-hash");
                    Thread.Sleep(250);
                    return 8;
                }
                LauncherSelfUpdater.ScheduleCleanup(args);
                Stopwatch timer = Stopwatch.StartNew();
                while (timer.ElapsedMilliseconds < 6000 &&
                    !File.Exists(Path.Combine(LauncherConstants.SettingsDirectory, "result"))) Thread.Sleep(50);
                Thread.Sleep(350);
                return 0;
            }
            catch (Exception error)
            {
                Console.Error.WriteLine(error);
                return 9;
            }
        }
    }
}
