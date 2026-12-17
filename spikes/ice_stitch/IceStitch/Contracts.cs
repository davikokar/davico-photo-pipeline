using System.Collections.Generic;
using System.IO;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using System.Text;

namespace IceStitch
{
    // DataContractJsonSerializer skips field initialisers, so defaults are applied by the readers.

    [DataContract]
    public sealed class Job
    {
        [DataMember(Name = "ice_dir")] public string IceDir;
        [DataMember(Name = "images")] public List<string> Images;
        [DataMember(Name = "output")] public string Output;
        [DataMember(Name = "projection")] public string Projection;
        [DataMember(Name = "crop_mode")] public string CropMode;
        [DataMember(Name = "jpeg_quality")] public int? JpegQuality;
        [DataMember(Name = "scale")] public float? Scale;
        [DataMember(Name = "cache_dir")] public string CacheDir;
        [DataMember(Name = "cache_memory_mb")] public long? CacheMemoryMb;
        [DataMember(Name = "task_timeout_sec")] public int? TaskTimeoutSec;
        [DataMember(Name = "previews")] public PreviewJob Previews;
    }

    [DataContract]
    public sealed class PreviewJob
    {
        [DataMember(Name = "projections")] public List<string> Projections;
        [DataMember(Name = "dir")] public string Dir;
        [DataMember(Name = "scale")] public float? Scale;
        [DataMember(Name = "crop_mode")] public string CropMode;
    }

    [DataContract]
    public sealed class Result
    {
        [DataMember(Name = "ok", Order = 0)] public bool Ok;
        [DataMember(Name = "error", Order = 1, EmitDefaultValue = false)] public string Error;
        [DataMember(Name = "image_count", Order = 2)] public int ImageCount;
        [DataMember(Name = "aligned_count", Order = 3)] public int AlignedCount;
        [DataMember(Name = "motion_model", Order = 4)] public string MotionModel;
        [DataMember(Name = "default_projection", Order = 5)] public string DefaultProjection;
        [DataMember(Name = "output", Order = 6, EmitDefaultValue = false)] public Render Output;
        [DataMember(Name = "previews", Order = 7)] public List<Render> Previews = new List<Render>();
        [DataMember(Name = "warnings", Order = 8)] public List<string> Warnings = new List<string>();
        [DataMember(Name = "timings_sec", Order = 9)] public Dictionary<string, double> TimingsSec = new Dictionary<string, double>();
    }

    [DataContract]
    public sealed class Render
    {
        [DataMember(Name = "path", Order = 0)] public string Path;
        [DataMember(Name = "projection", Order = 1)] public string Projection;
        [DataMember(Name = "crop_mode", Order = 2)] public string CropMode;
        [DataMember(Name = "scale", Order = 3)] public float Scale;
        [DataMember(Name = "projected_size", Order = 4)] public int[] ProjectedSize;
        [DataMember(Name = "auto_crop_rect", Order = 5)] public int[] AutoCropRect;
        [DataMember(Name = "export_rect", Order = 6)] public int[] ExportRect;
    }

    internal static class Json
    {
        private static readonly DataContractJsonSerializerSettings Settings =
            new DataContractJsonSerializerSettings { UseSimpleDictionaryFormat = true };

        public static T Read<T>(string path)
        {
            using (var stream = File.OpenRead(path))
                return (T)new DataContractJsonSerializer(typeof(T), Settings).ReadObject(stream);
        }

        public static string Write<T>(T value)
        {
            using (var stream = new MemoryStream())
            {
                new DataContractJsonSerializer(typeof(T), Settings).WriteObject(stream, value);
                return Encoding.UTF8.GetString(stream.ToArray());
            }
        }
    }
}
