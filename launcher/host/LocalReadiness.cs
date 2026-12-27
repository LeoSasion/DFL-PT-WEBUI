using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Web.Script.Serialization;

namespace DflPtWebUi.Launcher
{
    internal static class LocalReadiness
    {
        public static bool NeedsRelocation(string root)
        {
            string config = ProjectLocator.AssertWritableChildPath(root, ".venv/pyvenv.cfg");
            string python = ProjectLocator.AssertWritableChildPath(root, "_internal/python_base/python.exe");
            if (!File.Exists(config) || !File.Exists(python) ||
                !File.Exists(ProjectLocator.AssertWritableChildPath(root, ".venv/Scripts/python.exe"))) return false;
            foreach (string line in File.ReadLines(config)) {
                string[] pair = line.Split(new char[] { '=' }, 2);
                if (pair.Length != 2 || pair[0].Trim() != "home") continue;
                string home = pair[1].Trim();
                return !Path.IsPathRooted(home) || !String.Equals(home.TrimEnd('\\','/'), Path.GetDirectoryName(python), StringComparison.OrdinalIgnoreCase);
            }
            return false;
        }

        // Installation receipts describe a previous run. Check the current
        // manifest and both complete groups, including TUFA prompts and code.
        public static string ExtractionIssue(string root)
        {
            try {
                string file = ProjectLocator.AssertWritableChildPath(root, "release/vision-assets.json");
                var manifest = (Dictionary<string, object>)new JavaScriptSerializer().DeserializeObject(File.ReadAllText(file));
                if (Convert.ToInt32(manifest["schemaVersion"]) != 1) throw new InvalidDataException();
                var needed = new Dictionary<string,string> {
                    { "yolo26s-face", "yolo26s-face.pt" }, { "tufa", "weights/model.pth" }
                };
                foreach (Dictionary<string,object> group in (object[])manifest["groups"]) {
                    string id = (string)group["id"];
                    if (!needed.ContainsKey(id)) continue;
                    string folder = "_internal/vision_models/production/" + id;
                    if ((string)group["installRoot"] != folder) throw new InvalidDataException();
                    bool found = false;
                    foreach (Dictionary<string,object> item in (object[])group["files"]) {
                        string name = (string)item["path"];
                        if (String.IsNullOrEmpty(name) || name.Contains("..") || name.IndexOfAny(new char[] { '\\', ':' }) >= 0)
                            throw new InvalidDataException();
                        string target = ProjectLocator.AssertWritableChildPath(root, folder + "/" + name);
                        if (!File.Exists(target)) return id + " 缺少 " + name;
                        using (FileStream input = File.OpenRead(target))
                        using (SHA256 hash = SHA256.Create()) {
                            if (input.Length != Convert.ToInt64(item["sizeBytes"]) ||
                                BitConverter.ToString(hash.ComputeHash(input)).Replace("-", "").ToLowerInvariant() != (string)item["sha256"])
                                return id + " 校验失败 " + name;
                        }
                        if (name == needed[id]) found = true;
                    }
                    if (!found) throw new InvalidDataException();
                    needed.Remove(id);
                }
                return needed.Count == 0 ? null : "默认提取资源清单不完整";
            }
            catch (Exception) { return "无法核对默认提取资源，请检查清单、目录或文件权限"; }
        }
    }
}
