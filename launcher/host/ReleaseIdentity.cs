using System;
using System.Collections.Generic;
using System.IO;
using System.Web.Script.Serialization;

namespace DflPtWebUi.Launcher
{
    internal static class ReleaseIdentity
    {
        public static string LauncherVersion
        {
            get { return typeof(ReleaseIdentity).Assembly.GetName().Version.ToString(3) + "-preview"; }
        }
        private static Dictionary<string, object> Read(string path)
        {
            if (!File.Exists(path) || new FileInfo(path).Length > 65536) return new Dictionary<string, object>();
            try { return new JavaScriptSerializer().DeserializeObject(File.ReadAllText(path)) as Dictionary<string, object> ?? new Dictionary<string, object>(); }
            catch { return new Dictionary<string, object>(); }
        }
        public static object Get(string root)
        {
            Dictionary<string, object> version = Read(Path.Combine(root, "release", "version.json"));
            if (version.Count == 0) version = Read(Path.Combine(LauncherPayload.GetPath("bootstrap"), "version.json"));
            // The fallback cannot verify provenance without the inventory check.
            return new Dictionary<string, object> {
                {"applicationVersion", version.ContainsKey("version") ? version["version"] : "unknown"},
                {"launcherVersion", LauncherVersion},
                {"installationSource", "未验证"},
                {"sourceCommit", "未验证"},
                {"archiveSha256", null}
            };
        }
        public static object UpgradeTarget()
        {
            Dictionary<string, object> pin = Read(Path.Combine(LauncherPayload.GetPath("bootstrap"), "source-pin.json"));
            return new Dictionary<string, object> {
                {"applicationVersion", pin.ContainsKey("applicationVersion") ? pin["applicationVersion"] : "unknown"},
                {"sourceCommit", pin.ContainsKey("sourceCommit") ? pin["sourceCommit"] : "unverified"},
                {"upgradeFrom", pin.ContainsKey("upgradeFrom") ? pin["upgradeFrom"] : new object[0]},
                {"archiveSha256", pin.ContainsKey("archiveSha256") ? pin["archiveSha256"] : "unverified"}
            };
        }
    }
}
