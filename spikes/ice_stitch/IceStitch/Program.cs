using System;
using System.Configuration;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;

namespace IceStitch
{
    /// <summary>
    /// Headless panorama stitching with the Microsoft ICE engine (StitchEngine.dll).
    /// Usage: ice_stitch.exe job.json [result.json]   (result goes to stdout when no path is given; logs go to stderr)
    /// </summary>
    internal static class Program
    {
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool SetDllDirectory(string path);

        private static int Main(string[] args)
        {
            if (args.Length < 1 || args.Length > 2)
            {
                Console.Error.WriteLine("usage: ice_stitch.exe job.json [result.json]");
                return 2;
            }

            Result result;
            try
            {
                var job = Json.Read<Job>(args[0]);
                PrepareEngineLoading(ResolveIceDir(job));
                // Kept in a separate class so StitchEngine types are only resolved after the hooks above are in place.
                result = Stitcher.Run(job);
            }
            catch (Exception ex)
            {
                Log.Write($"ERROR: {ex}");
                result = new Result { Ok = false, Error = ex.Message };
            }

            var json = Json.Write(result);
            if (args.Length == 2)
                File.WriteAllText(args[1], json, new UTF8Encoding(false));
            else
                Console.Out.WriteLine(json);
            return result.Ok ? 0 : 1;
        }

        private static string ResolveIceDir(Job job)
        {
            var iceDir = !string.IsNullOrWhiteSpace(job.IceDir) ? job.IceDir : ConfigurationManager.AppSettings["IceDir"];
            if (string.IsNullOrWhiteSpace(iceDir))
                throw new InvalidOperationException("ICE folder not set: add 'IceDir' to ice_stitch.exe.config or 'ice_dir' to the job");
            return iceDir;
        }

        private static void PrepareEngineLoading(string iceDir)
        {
            if (!File.Exists(Path.Combine(iceDir, "StitchEngine.dll")))
                throw new FileNotFoundException($"StitchEngine.dll not found in '{iceDir}'");

            SetDllDirectory(iceDir);
            AppDomain.CurrentDomain.AssemblyResolve += (_, e) =>
            {
                var candidate = Path.Combine(iceDir, new AssemblyName(e.Name).Name + ".dll");
                return File.Exists(candidate) ? Assembly.LoadFrom(candidate) : null;
            };
        }
    }

    internal static class Log
    {
        public static void Write(string message) =>
            Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss} {message}");
    }
}
