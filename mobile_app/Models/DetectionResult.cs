namespace SeedCounter.Models;

/// <summary>Axis-aligned bounding box in pixel coordinates.</summary>
public record BoundingBox(float X1, float Y1, float X2, float Y2)
{
    public float Width  => X2 - X1;
    public float Height => Y2 - Y1;
    public float Area   => Width * Height;

    /// <summary>Intersection-over-Union with another box.</summary>
    public float IoU(BoundingBox other)
    {
        float ix1 = MathF.Max(X1, other.X1);
        float iy1 = MathF.Max(Y1, other.Y1);
        float ix2 = MathF.Min(X2, other.X2);
        float iy2 = MathF.Min(Y2, other.Y2);

        float interArea = MathF.Max(0, ix2 - ix1) * MathF.Max(0, iy2 - iy1);
        float unionArea = Area + other.Area - interArea;
        return unionArea > 0 ? interArea / unionArea : 0f;
    }
}

/// <summary>One detected seed with its classification.</summary>
public class SeedDetection
{
    public BoundingBox Box       { get; init; } = null!;
    public string      Label     { get; init; } = "unknown";   // "whole" | "broken"
    public float       Confidence { get; init; }
}

/// <summary>Full result returned from OnnxInferenceService.AnalyzeAsync().</summary>
public class SeedAnalysisResult
{
    public List<SeedDetection> Detections   { get; init; } = [];
    public int                 WholeCount   => Detections.Count(d => d.Label == "whole");
    public int                 BrokenCount  => Detections.Count(d => d.Label == "broken");
    public int                 TotalCount   => Detections.Count;

    /// <summary>JPEG bytes of the annotated image (boxes + labels drawn on).</summary>
    public byte[]? AnnotatedImageBytes { get; set; }
}
