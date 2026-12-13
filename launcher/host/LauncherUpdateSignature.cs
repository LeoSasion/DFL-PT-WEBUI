namespace DflPtWebUi.Launcher
{
    using System;
    using System.Collections.Generic;
    using System.Globalization;
    using System.IO;
    using System.Reflection;
    using System.Security.Cryptography;
    using System.Text;
    using System.Text.RegularExpressions;
    using System.Web.Script.Serialization;

    // Policy and verifier belong to the running EXE. A downloaded manifest,
    // a settings file or a neighboring DLL cannot nominate another trust root.
    internal static class LauncherUpdateSignature
    {
        private const string LibrarySha256 = "4F96977E9C67334742C683410B3A361258219F0D3084A5E0BC10FBA96CF23A0D";
        private static readonly UTF8Encoding Utf8 = new UTF8Encoding(false, true);
        private delegate bool VerifySignature(byte[] sig, int sigOff, byte[] key, int keyOff, byte[] data, int off, int len);
        private static readonly Lazy<VerifySignature> VerifyBytes = new Lazy<VerifySignature>(LoadVerifier);

        private static byte[] Resource(string suffix, int limit)
        {
            using (Stream stream = typeof(LauncherUpdateSignature).Assembly.GetManifestResourceStream(
                "DflPtWebUi.Launcher." + suffix))
            {
                if (stream == null || stream.Length <= 0 || stream.Length > limit)
                    throw new InvalidDataException("启动器签名验证资源缺失或大小不正确。");
                using (BinaryReader reader = new BinaryReader(stream))
                    return reader.ReadBytes((int)stream.Length);
            }
        }

        private static VerifySignature LoadVerifier()
        {
            byte[] library = Resource("Ed25519", 8 * 1024 * 1024);
            using (SHA256 hash = SHA256.Create())
                if (BitConverter.ToString(hash.ComputeHash(library)).Replace("-", "") != LibrarySha256)
                    throw new InvalidDataException("启动器签名验证组件校验失败。");
            // Load only the exact embedded bytes before the UI runtime exists.
            Type algorithm = Assembly.Load(library).GetType("Org.BouncyCastle.Math.EC.Rfc8032.Ed25519", true);
            MethodInfo verify = algorithm.GetMethod("Verify", new Type[] { typeof(byte[]), typeof(int), typeof(byte[]),
                typeof(int), typeof(byte[]), typeof(int), typeof(int) });
            return (VerifySignature)Delegate.CreateDelegate(typeof(VerifySignature), verify);
        }

        private static byte[] Decode(string value, int size)
        {
            byte[] bytes = Convert.FromBase64String(value);
            if (bytes.Length != size || Convert.ToBase64String(bytes) != value)
                throw new InvalidDataException("启动器签名或公钥格式无效。");
            return bytes;
        }

        public static bool Check(Dictionary<string, object> root, Version version)
        {
            var serializer = new JavaScriptSerializer { MaxJsonLength = 65536, RecursionLimit = 32 };
            var policy = serializer.DeserializeObject(Utf8.GetString(Resource("UpdatePolicy", 65536)).TrimStart('\uFEFF'))
                as Dictionary<string, object>;
            if (policy == null || !Object.Equals(policy["schemaVersion"], 1) || !(policy["trustedKeys"] is object[]))
                throw new InvalidDataException("启动器签名策略不正确。");
            Version threshold = LauncherUpdateManifest.ParseVersion(policy["requiredFromVersion"] as string);
            object raw;
            if (!root.TryGetValue("signature", out raw))
            {
                if (version.CompareTo(threshold) >= 0)
                    throw new InvalidDataException("此版本的启动器必须包含 Ed25519 签名。");
                return false;
            }
            var signature = raw as Dictionary<string, object>;
            if (signature == null || !Object.Equals(signature["algorithm"], "ed25519"))
                throw new InvalidDataException("启动器签名算法无效。");
            string id = signature["keyId"] as string;
            if (id == null || !Regex.IsMatch(id, @"\A[A-Za-z0-9][A-Za-z0-9._-]{7,63}\z"))
                throw new InvalidDataException("启动器签名密钥标识无效。");
            byte[] key = null;
            foreach (var entry in (object[])policy["trustedKeys"])
            {
                var trusted = (Dictionary<string, object>)entry;
                if (!Object.Equals(trusted["keyId"], id)) continue;
                if (key != null) throw new InvalidDataException("签名公钥标识重复。");
                // RFC 8410 SubjectPublicKeyInfo for id-Ed25519, absent parameters.
                key = Decode((string)trusted["publicKeySpkiBase64"], 44);
                if (BitConverter.ToString(key, 0, 12) != "30-2A-30-05-06-03-2B-65-70-03-21-00")
                    throw new InvalidDataException("启动器公钥不是 Ed25519。");
            }
            if (key == null) throw new InvalidDataException("启动器签名密钥不受信任。");
            byte[] bytes = Decode((string)signature["value"], 64);
            var payload = new Dictionary<string, object>(root);
            payload.Remove("signature");
            var canonical = new StringBuilder();
            WriteJson(canonical, payload);
            byte[] message = Utf8.GetBytes(canonical.ToString());
            if (!VerifyBytes.Value(bytes, 0, key, 12, message, 0, message.Length))
                throw new InvalidDataException("启动器更新清单签名验证失败。");
            return true;
        }

        // Match tools/update-channel-signature.mjs, including extension fields,
        // ordinal UTF-16 key ordering and JSON.stringify string escapes.
        private static void WriteJson(StringBuilder output, object value)
        {
            var map = value as Dictionary<string, object>;
            var items = value as object[];
            if (map != null)
            {
                var names = new List<string>(map.Keys);
                names.Sort(StringComparer.Ordinal);
                output.Append('{');
                for (int i = 0; i < names.Count; ++i)
                {
                    if (i > 0) output.Append(',');
                    WriteJson(output, names[i]);
                    output.Append(':');
                    WriteJson(output, map[names[i]]);
                }
                output.Append('}');
            }
            else if (items != null)
            {
                output.Append('[');
                for (int i = 0; i < items.Length; ++i)
                {
                    if (i > 0) output.Append(',');
                    WriteJson(output, items[i]);
                }
                output.Append(']');
            }
            else if (value is string)
            {
                output.Append('"');
                foreach (char c in (string)value)
                {
                    switch (c)
                    {
                        case '"': output.Append("\\\""); break;
                        case '\\': output.Append("\\\\"); break;
                        case '\b': output.Append("\\b"); break;
                        case '\f': output.Append("\\f"); break;
                        case '\n': output.Append("\\n"); break;
                        case '\r': output.Append("\\r"); break;
                        case '\t': output.Append("\\t"); break;
                        default:
                            if (c < 32) output.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                            else output.Append(c);
                            break;
                    }
                }
                output.Append('"');
            }
            else if (value == null) output.Append("null");
            else if (value is bool) output.Append((bool)value ? "true" : "false");
            else if (value is int || (value is long && (long)value >= -9007199254740991L && (long)value <= 9007199254740991L))
                output.Append(Convert.ToString(value, CultureInfo.InvariantCulture));
            else throw new InvalidDataException("签名清单只支持安全范围内的整数。");
        }
    }
}
