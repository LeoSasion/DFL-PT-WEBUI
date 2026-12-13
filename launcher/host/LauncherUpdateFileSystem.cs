using System;
using System.IO;
using System.Security.Cryptography;

namespace DflPtWebUi.Launcher
{
    internal static class LauncherUpdateFileSystem
    {
        public static void EnsurePlainDirectory(string path)
        {
            string full = Path.GetFullPath(path);
            if (!Directory.Exists(full))
            {
                string parent = Path.GetDirectoryName(full);
                if (parent == null) throw new DirectoryNotFoundException(full);
                EnsurePlainDirectory(parent);
                Directory.CreateDirectory(full);
            }
            RequirePlainPath(full);
        }

        public static void RequirePlainPath(string path)
        {
            string current = Path.GetFullPath(path);
            while (current != null)
            {
                if ((File.GetAttributes(current) & FileAttributes.ReparsePoint) != 0)
                    throw new InvalidOperationException("更新路径不能使用重解析点。");
                current = Path.GetDirectoryName(current);
            }
        }

        public static string ComputeFileSha256(string path)
        {
            RequirePlainPath(path);
            using (SHA256 sha = SHA256.Create())
            using (FileStream stream = File.OpenRead(path))
                return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", String.Empty).ToLowerInvariant();
        }

        public static void RequireContent(string path, string expectedHash, long expectedLength)
        {
            if (!File.Exists(path) || (expectedLength >= 0 && new FileInfo(path).Length != expectedLength)
                || !String.Equals(ComputeFileSha256(path), expectedHash, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("启动器文件的大小或 SHA-256 校验失败，已保留现有文件。");
        }

        public static void ReplaceWithBackup(string stagingPath, string targetPath, string backupPath,
            string expectedCurrentSha256, string expectedNewSha256, long expectedNewSize)
        {
            string directory = Path.GetDirectoryName(Path.GetFullPath(targetPath));
            if (!String.Equals(directory, Path.GetDirectoryName(Path.GetFullPath(stagingPath)), StringComparison.OrdinalIgnoreCase)
                || !String.Equals(directory, Path.GetDirectoryName(Path.GetFullPath(backupPath)), StringComparison.OrdinalIgnoreCase)
                || File.Exists(backupPath) || Directory.Exists(backupPath))
                throw new InvalidOperationException("更新文件必须在同一目录，且不能覆盖已有备份。");
            RequireContent(stagingPath, expectedNewSha256, expectedNewSize);
            RequireContent(targetPath, expectedCurrentSha256, -1);
            // Never remove the live name first on filesystems without atomic replacement.
            File.Replace(stagingPath, targetPath, backupPath, true);
        }

        public static void RestoreBackup(string targetPath, string backupPath,
            string expectedCurrentSha256, string expectedNewSha256)
        {
            RequireContent(backupPath, expectedCurrentSha256, -1);
            if (File.Exists(targetPath))
            {
                string failedPath = targetPath + ".failed-" + Guid.NewGuid().ToString("N") + ".tmp";
                ReplaceWithBackup(backupPath, targetPath, failedPath, expectedNewSha256, expectedCurrentSha256, -1);
                RequireContent(targetPath, expectedCurrentSha256, -1);
                RequireContent(failedPath, expectedNewSha256, -1);
                // A locked rejected copy must not prevent the restored launcher from starting.
                try { File.Delete(failedPath); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            else
            {
                File.Move(backupPath, targetPath);
                RequireContent(targetPath, expectedCurrentSha256, -1);
            }
        }
    }
}
