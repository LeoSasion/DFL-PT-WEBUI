using System;
using System.IO;
using DflPtWebUi.Launcher;

internal static class CheckSignature
{
    private static int Main(string[] args)
    {
        try
        {
            string json = File.ReadAllText(args[0]);
            LauncherUpdateManifest parsed = LauncherUpdateManifest.Parse(json);
            if (parsed.RawJson != json) return 1;
            Console.WriteLine(parsed.SignatureVerified ? "trusted" : "legacy");
            return 0;
        }
        catch (Exception error)
        {
            if (args.Length > 1) Console.Error.WriteLine(error);
            Console.WriteLine("rejected");
            return 0;
        }
    }
}
