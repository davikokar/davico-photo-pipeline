using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Windows;
using Microsoft.Research.ICE.Stitching;

namespace IceStitch
{
    internal enum CropMode
    {
        Crop,   // largest inscribed rectangle (ICE auto crop)
        None,   // full projected extent, empty areas left as background
        Fill,   // full projected extent, empty areas filled by ICE image completion
    }

    internal static class Stitcher
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static Result Run(Job job)
        {
            var total = Stopwatch.StartNew();
            var result = new Result();

            var images = (job.Images ?? new List<string>()).Select(Path.GetFullPath).ToList();
            if (images.Count < 2)
                throw new ArgumentException("at least 2 images are required");
            foreach (var missing in images.Where(p => !File.Exists(p)))
                throw new FileNotFoundException($"image not found: {missing}");

            var requestedProjection = ParseProjection(job.Projection);
            var cropMode = ParseCropMode(job.CropMode);
            var cacheDir = job.CacheDir ?? Path.Combine(Path.GetTempPath(), "ice_stitch_cache");
            Directory.CreateDirectory(cacheDir);

            using (var engine = new Engine(TimeSpan.FromSeconds(job.TaskTimeoutSec ?? 3600), result.TimingsSec))
            {
                var w = engine.Wrapper;
                w.SetImageCacheMemoryLimit((ulong)(job.CacheMemoryMb ?? 8192) * 1024 * 1024);
                w.ClearImageCacheLocations();
                w.AddImageCacheLocations(new List<string> { cacheDir });

                var project = new StitchProjectInfo
                {
                    CameraMotion = MotionModel.Automatic,
                    Projection = requestedProjection ?? MapType.Unknown,
                };
                foreach (var path in images)
                    project.SourceImages.Add(new ImageInfo(path, null));
                if (!w.InitializeFromProjectInfo(project))
                    throw new InvalidOperationException($"initialize failed: {w.LastErrorMessage}");

                engine.Run("align", w.StartAligning);
                result.ImageCount = w.ImageCount;
                result.AlignedCount = w.AlignedCount;
                result.MotionModel = w.ActualMotionModel.ToString();
                if (w.AlignedCount < 2)
                    throw new InvalidOperationException($"only {w.AlignedCount} of {w.ImageCount} images could be aligned");
                if (w.AlignedCount < w.ImageCount)
                    result.Warnings.Add($"only {w.AlignedCount} of {w.ImageCount} images aligned");

                var defaultProjection = w.Projection;
                result.DefaultProjection = defaultProjection.ToString();
                // Projections only apply to rotational (3D) camera motion; planar motions are rendered flat.
                var canProject = w.ActualMotionModel == MotionModel.Rotation3D;
                if (requestedProjection.HasValue && !canProject)
                    result.Warnings.Add($"projection ignored for motion model {w.ActualMotionModel}");

                var previews = job.Previews;
                if (previews?.Projections != null && previews.Projections.Count > 0)
                {
                    if (!canProject)
                        result.Warnings.Add($"previews skipped: motion model {w.ActualMotionModel} has no projection choice");
                    else
                    {
                        var dir = previews.Dir ?? Path.GetDirectoryName(Path.GetFullPath(job.Output ?? images[0]));
                        var previewCrop = previews.CropMode == null ? cropMode : ParseCropMode(previews.CropMode);
                        foreach (var name in previews.Projections)
                        {
                            var projection = ParseProjection(name).Value;
                            var path = Path.Combine(dir, $"preview_{projection.ToString().ToLowerInvariant()}.jpg");
                            result.Previews.Add(Render(engine, projection, previewCrop, path, previews.Scale ?? 0.25f,
                                job.JpegQuality ?? 90, $"preview_{projection}"));
                        }
                    }
                }

                if (job.Output != null)
                {
                    MapType? projection = canProject ? requestedProjection ?? defaultProjection : (MapType?)null;
                    result.Output = Render(engine, projection, cropMode, Path.GetFullPath(job.Output), job.Scale ?? 1f,
                        job.JpegQuality ?? 95, "output");
                }
            }

            result.TimingsSec["total"] = Math.Round(total.Elapsed.TotalSeconds, 2);
            result.Ok = true;
            return result;
        }

        private static Render Render(Engine engine, MapType? projection, CropMode cropMode, string path, float scale,
            int quality, string label)
        {
            var w = engine.Wrapper;
            if (projection.HasValue && w.Projection != projection.Value)
                w.Projection = projection.Value;

            engine.Run($"{label}.composite", w.StartCompositing);
            engine.Run($"{label}.project", w.StartProjecting);

            var size = w.ProjectedSize;
            var full = new Int32Rect(0, 0, size.Width, size.Height);
            var autoCrop = (Int32Rect)w.AutomaticCropRect;
            var rect = cropMode == CropMode.Crop ? autoCrop : full;
            if (rect.IsEmpty || rect.Width <= 0 || rect.Height <= 0)
                throw new InvalidOperationException($"{label}: empty export rectangle (crop mode {cropMode})");

            if (cropMode == CropMode.Fill)
                engine.Run($"{label}.complete", w.StartCompleting);
            w.SetCropRect(rect);

            Directory.CreateDirectory(Path.GetDirectoryName(path));
            var options = new OutputOptions(ExportFormat.JPEG, quality, false, false, false);
            engine.Run($"{label}.export", () => w.StartExporting(path, rect, scale, options, cropMode == CropMode.Fill));

            return new Render
            {
                Path = path,
                Projection = w.Projection.ToString(),
                CropMode = cropMode.ToString().ToLowerInvariant(),
                Scale = scale,
                ProjectedSize = new[] { size.Width, size.Height },
                AutoCropRect = ToArray(autoCrop),
                ExportRect = ToArray(rect),
            };
        }

        private static int[] ToArray(Int32Rect r) => new[] { r.X, r.Y, r.Width, r.Height };

        private static MapType? ParseProjection(string name)
        {
            if (string.IsNullOrWhiteSpace(name))
                return null;
            if (Enum.TryParse(name.Replace("_", ""), true, out MapType value) && value != MapType.Unknown)
                return value;
            throw new ArgumentException($"unknown projection '{name}'");
        }

        private static CropMode ParseCropMode(string name)
        {
            if (string.IsNullOrWhiteSpace(name))
                return CropMode.Crop;
            if (Enum.TryParse(name, true, out CropMode value))
                return value;
            throw new ArgumentException($"unknown crop_mode '{name}' (expected crop, none, fill)");
        }
    }

    /// <summary>Runs the engine's asynchronous tasks one at a time and waits for their completion callback.</summary>
    internal sealed class Engine : IDisposable
    {
        private readonly AutoResetEvent _done = new AutoResetEvent(false);
        private readonly TimeSpan _timeout;
        private readonly Dictionary<string, double> _timings;
        private string _task;
        private int _lastReported = -1;

        public StitchEngineWrapper Wrapper { get; } = new StitchEngineWrapper();

        public Engine(TimeSpan timeout, Dictionary<string, double> timings)
        {
            _timeout = timeout;
            _timings = timings;
            Wrapper.TaskCompleted += (_, __) => _done.Set();
            Wrapper.ProgressChanged += (_, __) => ReportProgress();
        }

        public void Run(string task, Func<bool> start)
        {
            _task = task;
            _lastReported = -1;
            _done.Reset();
            Wrapper.ClearLastError();
            Log.Write($"[{task}] start");
            var sw = Stopwatch.StartNew();

            if (!start())
                throw new InvalidOperationException($"{task}: failed to start: {Wrapper.LastErrorMessage}");
            if (!_done.WaitOne(_timeout))
            {
                Wrapper.CancelTasksAndWait();
                throw new TimeoutException($"{task}: no completion after {_timeout.TotalSeconds:F0} s");
            }
            if (Wrapper.HasLastError)
                throw new InvalidOperationException($"{task}: error 0x{Wrapper.LastError:X8}: {Wrapper.LastErrorMessage}");

            _timings[task] = Math.Round(sw.Elapsed.TotalSeconds, 2);
            Log.Write($"[{task}] done in {sw.Elapsed.TotalSeconds:F1} s");
        }

        private void ReportProgress()
        {
            var pct = (int)Wrapper.Progress;
            if (pct / 10 == _lastReported / 10)
                return;
            _lastReported = pct;
            Log.Write($"[{_task}] {pct}%");
        }

        public void Dispose()
        {
            Wrapper.Dispose();
            _done.Dispose();
        }
    }
}
