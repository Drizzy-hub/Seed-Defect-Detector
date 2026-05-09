using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SeedCounter.Models;
using SkiaSharp;

namespace SeedCounter.Services;

/// <summary>
/// Runs the two-stage seed defect pipeline entirely on-device using ONNX Runtime.
///
/// Stage 1 – Detector   (detector.onnx)
///   Input  : [1, 3, 640, 640]  float32, RGB, normalised to [0,1], letterboxed
///   Output : [1, 8, 8400]      [cx, cy, w, h, paddy_score, peas_score, soybean_score, wheat_score]
///   Classes: {0:Paddy, 1:Peas, 2:Soybean, 3:Wheat} — we filter to Wheat only (index 3)
///
/// Stage 2 – Classifier (classifier.onnx)
///   Input  : [1, 3, 224, 224]  float32, RGB, ImageNet normalised
///   Output : [1, 2]            [prob_broken, prob_whole] (softmax)
///   Classes: {0:broken, 1:whole} — alphabetical Ultralytics ordering
/// </summary>
public class OnnxInferenceService : IDisposable
{
    // ── Model constants ────────────────────────────────────────────────────
    private const int   DetectorSize       = 640;
    private const int   ClassifierSize     = 224;
    private const int   ClassifierScaleSize = 224;  // resize shorter edge before center crop (matches Ultralytics ONNX classify_transforms)
    private const float DetConfThreshold   = 0.15f;
    private const float NmsIouThreshold    = 0.50f;
    private const int   CropPadding        = 5;      // pixels added around each box
    private const float BrokenConfThreshold = 0.50f;  // min confidence to label a seed broken

    // Detector class index to filter on (best.pt: 0=Paddy,1=Peas,2=Soybean,3=Wheat)
    private const int   WheatClassIndex    = 3;

    private static readonly string[] ClassNames = ["broken", "whole"]; // alphabetical

    // No ImageNet normalisation — the ONNX model has it baked into the graph.
    // Ultralytics exports classifier ONNX with normalisation inside, so we only divide by 255.

    // Annotation colours (BGR order doesn't apply — SkiaSharp uses ARGB)
    private static readonly SKColor ColourWhole   = SKColor.Parse("#FF00CC44");
    private static readonly SKColor ColourBroken  = SKColor.Parse("#FFEE3333");
    private static readonly SKColor ColourUnknown = SKColor.Parse("#FF888888");

    // ── State ──────────────────────────────────────────────────────────────
    private InferenceSession? _detector;
    private InferenceSession? _classifier;
    private bool _disposed;

    // ── Initialization ─────────────────────────────────────────────────────

    /// <summary>
    /// Load both ONNX models from the app bundle (Resources/Raw/).
    /// Call once at startup before any Analyze calls.
    /// </summary>
    public async Task InitializeAsync()
    {
        var detectorBytes   = await LoadAssetAsync("detector.onnx");
        var classifierBytes = await LoadAssetAsync("classifier.onnx");

        var options = new SessionOptions();
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        _detector   = new InferenceSession(detectorBytes,   options);
        _classifier = new InferenceSession(classifierBytes, options);
    }

    private static async Task<byte[]> LoadAssetAsync(string fileName)
    {
        using var stream = await FileSystem.OpenAppPackageFileAsync(fileName);
        using var ms     = new MemoryStream();
        await stream.CopyToAsync(ms);
        return ms.ToArray();
    }

    // ── Public API ─────────────────────────────────────────────────────────

    /// <summary>
    /// Analyse a photo: detect seeds, classify each one, return annotated result.
    /// Runs on a background thread — safe to call from UI with await.
    /// </summary>
    public Task<SeedAnalysisResult> AnalyzeAsync(Stream imageStream)
        => Task.Run(() => Analyze(imageStream));

    // ── Pipeline ───────────────────────────────────────────────────────────

    private SeedAnalysisResult Analyze(Stream imageStream)
    {
        if (_detector is null || _classifier is null)
            throw new InvalidOperationException("Call InitializeAsync() first.");

        var (bitmap, exifOrigin) = DecodeWithExifOrientation(imageStream);
        using var _ = bitmap;
        if (bitmap is null)
            return new SeedAnalysisResult();

        // ── Illumination normalisation ─────────────────────────────────────
        // Stretches each channel to its 1st–99th percentile range so the model
        // sees consistent colours regardless of lighting conditions.
        using var normalised = NormalizeIllumination(bitmap);

        int origW = normalised.Width;
        int origH = normalised.Height;

        // ── Stage 1: detect seeds ──────────────────────────────────────────
        var (letterboxed, scale, padX, padY) = Letterbox(normalised, DetectorSize);
        var detInput = BitmapToDetectorTensor(letterboxed);
        var rawBoxes = RunDetector(detInput, origW, origH, scale, padX, padY);
        letterboxed.Dispose();

        // ── Stage 2: classify each seed ───────────────────────────────────
        var detections = new List<SeedDetection>();
        foreach (var box in rawBoxes)
        {
            using var crop     = CropWithPadding(normalised, box, CropPadding);
            using var resized  = ResizeAndCenterCrop(crop, ClassifierSize, ClassifierScaleSize);
            var       clsInput = BitmapToClassifierTensor(resized);
            var       (label, conf) = RunClassifier(clsInput);

            detections.Add(new SeedDetection { Box = box, Label = label, Confidence = conf });
        }

        // ── Annotate original image (so user sees natural colours) ────────
        var annotatedBytes = DrawAnnotations(bitmap, detections);

        return new SeedAnalysisResult
        {
            Detections          = detections,
            AnnotatedImageBytes = annotatedBytes,
        };
    }

    // ── Detector helpers ───────────────────────────────────────────────────

    private List<BoundingBox> RunDetector(
        DenseTensor<float> input,
        int origW, int origH,
        float scale, int padX, int padY)
    {
        var inputs  = new[] { NamedOnnxValue.CreateFromTensor("images", input) };
        using var results = _detector!.Run(inputs);
        var output = results.First().AsTensor<float>();

        // output shape: [1, 8, 8400]
        int numAnchors    = output.Dimensions[2];
        int wheatColIndex = 4 + WheatClassIndex;   // = 7

        var candidates = new List<(BoundingBox box, float conf)>();

        for (int a = 0; a < numAnchors; a++)
        {
            float conf = output[0, wheatColIndex, a];
            if (conf < DetConfThreshold) continue;

            float cx = (output[0, 0, a] - padX) / scale;
            float cy = (output[0, 1, a] - padY) / scale;
            float w  = output[0, 2, a] / scale;
            float h  = output[0, 3, a] / scale;

            float x1 = MathF.Max(0, cx - w / 2f);
            float y1 = MathF.Max(0, cy - h / 2f);
            float x2 = MathF.Min(origW, cx + w / 2f);
            float y2 = MathF.Min(origH, cy + h / 2f);

            candidates.Add((new BoundingBox(x1, y1, x2, y2), conf));
        }

        return NonMaxSuppression(candidates);
    }

    private static List<BoundingBox> NonMaxSuppression(
        List<(BoundingBox box, float conf)> candidates)
    {
        var sorted  = candidates.OrderByDescending(c => c.conf).ToList();
        var kept    = new List<BoundingBox>();

        while (sorted.Count > 0)
        {
            var best = sorted[0];
            kept.Add(best.box);
            sorted.RemoveAt(0);
            sorted.RemoveAll(c => best.box.IoU(c.box) > NmsIouThreshold);
        }

        return kept;
    }

    // ── Classifier helpers ─────────────────────────────────────────────────

    private (string label, float confidence) RunClassifier(DenseTensor<float> input)
    {
        var inputs = new[] { NamedOnnxValue.CreateFromTensor("images", input) };
        using var results = _classifier!.Run(inputs);
        var output = results.First().AsTensor<float>();

        // output shape: [1, 2]  — [prob_broken, prob_whole]
        float probBroken = output[0, 0];
        float probWhole  = output[0, 1];

        if (probBroken >= BrokenConfThreshold)
            return ("broken", probBroken);
        else
            return ("whole",  probWhole);
    }

    // ── Preprocessing ──────────────────────────────────────────────────────

    /// <summary>
    /// Decode a JPEG/PNG stream and apply EXIF orientation so the bitmap is always
    /// right-side-up.  SkiaSharp's SKBitmap.Decode() ignores EXIF rotation — without
    /// this fix, portrait phone photos arrive as landscape images (4032×3024 instead
    /// of 3024×4032), causing the detector to see a sideways image and produce wrong
    /// coordinates and crop regions.
    /// </summary>
    private static (SKBitmap bitmap, SKEncodedOrigin origin) DecodeWithExifOrientation(Stream imageStream)
    {
        // Buffer once — we need the bytes for both SKCodec (metadata) and SKBitmap.Decode
        using var ms = new MemoryStream();
        imageStream.CopyTo(ms);
        var bytes = ms.ToArray();

        using var skData = SKData.CreateCopy(bytes);
        using var codec  = SKCodec.Create(skData);
        var origin = codec?.EncodedOrigin ?? SKEncodedOrigin.TopLeft;

        using var skData2 = SKData.CreateCopy(bytes);   // fresh reference for decode
        var bitmap = SKBitmap.Decode(skData2) ?? new SKBitmap();

        if (origin == SKEncodedOrigin.TopLeft)
            return (bitmap, origin);

        var rotated = ApplyExifOrientation(bitmap, origin);
        return (rotated, origin);
    }

    /// <summary>
    /// Rotate/flip <paramref name="src"/> to match its EXIF <paramref name="origin"/>.
    /// Disposes <paramref name="src"/> and returns a new correctly-oriented bitmap.
    /// </summary>
    private static SKBitmap ApplyExifOrientation(SKBitmap src, SKEncodedOrigin origin)
    {
        // Map common phone EXIF values → rotation matrix
        // RightTop  (EXIF 6): portrait shot held normally  →  rotate 90° CW
        // BottomRight(EXIF 3): upside-down                 →  rotate 180°
        // LeftBottom (EXIF 8): portrait held upside-down   →  rotate 270° CW
        SKBitmap rotated;

        switch (origin)
        {
            case SKEncodedOrigin.RightTop:          // 90° CW
                rotated = new SKBitmap(src.Height, src.Width);
                using (var c = new SKCanvas(rotated))
                {
                    c.Translate(src.Height, 0);
                    c.RotateDegrees(90);
                    c.DrawBitmap(src, 0, 0);
                }
                break;

            case SKEncodedOrigin.BottomRight:       // 180°
                rotated = new SKBitmap(src.Width, src.Height);
                using (var c = new SKCanvas(rotated))
                {
                    c.Translate(src.Width, src.Height);
                    c.RotateDegrees(180);
                    c.DrawBitmap(src, 0, 0);
                }
                break;

            case SKEncodedOrigin.LeftBottom:        // 270° CW
                rotated = new SKBitmap(src.Height, src.Width);
                using (var c = new SKCanvas(rotated))
                {
                    c.Translate(0, src.Width);
                    c.RotateDegrees(270);
                    c.DrawBitmap(src, 0, 0);
                }
                break;

            default:
                return src;
        }

        src.Dispose();
        return rotated;
    }

    /// <summary>
    /// Resize bitmap to fit inside targetSize×targetSize with grey letterboxing.
    /// Returns the resized bitmap + the scale factor and padding applied.
    /// </summary>
    private static (SKBitmap result, float scale, int padX, int padY) Letterbox(
        SKBitmap src, int targetSize)
    {
        float scale = (float)targetSize / Math.Max(src.Width, src.Height);
        int   newW  = (int)(src.Width  * scale);
        int   newH  = (int)(src.Height * scale);
        int   padX  = (targetSize - newW) / 2;
        int   padY  = (targetSize - newH) / 2;

        var canvas_bmp = new SKBitmap(targetSize, targetSize);
        using var canvas = new SKCanvas(canvas_bmp);
        canvas.Clear(new SKColor(114, 114, 114));   // YOLOv8 default grey

        using var resized = src.Resize(new SKImageInfo(newW, newH), new SKSamplingOptions(SKFilterMode.Linear));
        canvas.DrawBitmap(resized, padX, padY);

        return (canvas_bmp, scale, padX, padY);
    }

    /// <summary>Crop a seed from the original image with extra padding.</summary>
    private static SKBitmap CropWithPadding(SKBitmap src, BoundingBox box, int pad)
    {
        int x1 = Math.Max(0,        (int)(box.X1 - pad));
        int y1 = Math.Max(0,        (int)(box.Y1 - pad));
        int x2 = Math.Min(src.Width,  (int)(box.X2 + pad));
        int y2 = Math.Min(src.Height, (int)(box.Y2 + pad));

        var cropRect = new SKRectI(x1, y1, x2, y2);
        var cropped  = new SKBitmap(cropRect.Width, cropRect.Height);
        using var canvas = new SKCanvas(cropped);
        canvas.DrawBitmap(src, cropRect, new SKRect(0, 0, cropRect.Width, cropRect.Height));
        return cropped;
    }

    /// <summary>
    /// Resize so the shorter edge equals <paramref name="resizeSize"/>, then center-crop to
    /// <paramref name="cropSize"/>×<paramref name="cropSize"/>.
    /// Matches Ultralytics' classify_transforms: Resize(256) → CenterCrop(224).
    /// </summary>
    private static SKBitmap ResizeAndCenterCrop(SKBitmap src, int cropSize, int resizeSize)
    {
        // Scale so the shorter side == resizeSize (torchvision Resize(int) behaviour)
        float scale = (float)resizeSize / Math.Min(src.Width, src.Height);
        int   newW  = (int)Math.Round(src.Width  * scale);
        int   newH  = (int)Math.Round(src.Height * scale);

        using var scaled = src.Resize(new SKImageInfo(newW, newH), new SKSamplingOptions(SKFilterMode.Linear));

        // Center crop
        int x = (newW - cropSize) / 2;
        int y = (newH - cropSize) / 2;

        var cropped = new SKBitmap(cropSize, cropSize);
        using var canvas = new SKCanvas(cropped);
        canvas.DrawBitmap(scaled,
            new SKRectI(x, y, x + cropSize, y + cropSize),
            new SKRect(0, 0, cropSize, cropSize));
        return cropped;
    }

    /// <summary>
    /// Convert an SKBitmap to the [1, 3, 640, 640] float tensor the detector expects.
    /// Pixels normalised to [0, 1].
    /// Uses bulk Pixels read instead of per-pixel GetPixel() for ~100x faster tensor fill.
    /// </summary>
    private static DenseTensor<float> BitmapToDetectorTensor(SKBitmap bmp)
    {
        int size   = DetectorSize;
        var tensor = new DenseTensor<float>([1, 3, size, size]);
        var pixels = bmp.Pixels;   // one bulk copy — SKColor[]

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                var px = pixels[y * size + x];
                tensor[0, 0, y, x] = px.Red   / 255f;   // R
                tensor[0, 1, y, x] = px.Green / 255f;   // G
                tensor[0, 2, y, x] = px.Blue  / 255f;   // B
            }
        }

        return tensor;
    }

    /// <summary>
    /// Convert an SKBitmap crop to the [1, 3, 224, 224] float tensor the classifier
    /// expects. Pixels are ImageNet-normalised.
    /// Uses bulk Pixels read instead of per-pixel GetPixel() for ~100x faster tensor fill.
    /// </summary>
    private static DenseTensor<float> BitmapToClassifierTensor(SKBitmap bmp)
    {
        int size   = ClassifierSize;
        var tensor = new DenseTensor<float>([1, 3, size, size]);
        var pixels = bmp.Pixels;   // one bulk copy — SKColor[]

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                var px = pixels[y * size + x];
                tensor[0, 0, y, x] = px.Red   / 255f;
                tensor[0, 1, y, x] = px.Green / 255f;
                tensor[0, 2, y, x] = px.Blue  / 255f;
            }
        }

        return tensor;
    }

    // ── Annotation ─────────────────────────────────────────────────────────

    private static byte[] DrawAnnotations(SKBitmap bitmap, List<SeedDetection> detections)
    {
        using var surface = SKSurface.Create(new SKImageInfo(bitmap.Width, bitmap.Height));
        var canvas = surface.Canvas;
        canvas.DrawBitmap(bitmap, 0, 0);

        // Stroke width scaled so it is ~2px visible when the image is displayed on screen.
        // Phone screens are typically 0.3–0.4× the image resolution, so we need ~6px in
        // image-pixel space. We avoid per-box text labels — they become large filled
        // rectangles at high resolution and cover adjacent seeds.
        float strokeW = Math.Max(2f, bitmap.Width / 500f);   // ~6px for 3024-wide image

        using var boxPaint = new SKPaint { Style = SKPaintStyle.Stroke, StrokeWidth = strokeW };

        foreach (var det in detections)
        {
            boxPaint.Color = det.Label switch
            {
                "whole"  => ColourWhole,
                "broken" => ColourBroken,
                _        => ColourUnknown,
            };
            canvas.DrawRect(new SKRect(det.Box.X1, det.Box.Y1, det.Box.X2, det.Box.Y2), boxPaint);
        }

        // Summary overlay in top-right corner
        int whole  = detections.Count(d => d.Label == "whole");
        int broken = detections.Count(d => d.Label == "broken");
        DrawSummary(canvas, bitmap.Width, bitmap.Height, whole, broken);

        using var image = surface.Snapshot();
        using var data  = image.Encode(SKEncodedImageFormat.Jpeg, 90);
        return data.ToArray();
    }

    private static void DrawSummary(
        SKCanvas canvas, int imgWidth, int imgHeight,
        int whole, int broken)
    {
        // Font size and box size all proportional to the image width so the overlay
        // reads clearly at any resolution when scaled to fit the screen.
        float ts     = Math.Max(20f, imgWidth / 80f);   // ~38px for 3024-wide image
        float pad    = ts * 0.4f;
        float boxW   = ts * 5.5f;
        float boxH   = ts * 4.5f;
        float margin = ts * 0.4f;
        float x      = imgWidth  - boxW - margin;
        float y      = margin;

        using var fillPaint = new SKPaint { Style = SKPaintStyle.Fill };
        using var font      = new SKFont(SKTypeface.Default, ts);
        using var textPaint = new SKPaint { IsAntialias = true };

        fillPaint.Color = new SKColor(0, 0, 0, 200);
        canvas.DrawRoundRect(x, y, boxW, boxH, ts * 0.15f, ts * 0.15f, fillPaint);

        textPaint.Color = SKColors.White;
        canvas.DrawText($"Total : {whole + broken}", x + pad, y + ts * 1.1f,        SKTextAlign.Left, font, textPaint);

        textPaint.Color = ColourWhole;
        canvas.DrawText($"Whole : {whole}",          x + pad, y + ts * 2.3f,        SKTextAlign.Left, font, textPaint);

        textPaint.Color = ColourBroken;
        canvas.DrawText($"Broken: {broken}",         x + pad, y + ts * 3.5f,        SKTextAlign.Left, font, textPaint);
    }

    // ── Illumination normalisation (CLAHE) ────────────────────────────────

    /// <summary>
    /// Contrast Limited Adaptive Histogram Equalization (CLAHE) on the luminance
    /// channel. Divides the image into tiles and equalises each independently so
    /// seeds in dark corners are boosted relative to their local neighbourhood —
    /// something a global stretch cannot do.
    /// RGB is preserved by scaling R/G/B proportionally to the luminance change.
    /// </summary>
    private static SKBitmap NormalizeIllumination(SKBitmap src,
        int tileSize = 128, float clipLimit = 2.5f)
    {
        int w = src.Width, h = src.Height;
        var pixels = src.Pixels;

        int tilesX = (w + tileSize - 1) / tileSize;
        int tilesY = (h + tileSize - 1) / tileSize;

        // Step 1: extract luminance
        var luma = new byte[w * h];
        for (int i = 0; i < pixels.Length; i++)
        {
            var px = pixels[i];
            luma[i] = (byte)(0.299f * px.Red + 0.587f * px.Green + 0.114f * px.Blue);
        }

        // Step 2: build CLAHE LUT per tile
        var luts = new byte[tilesY * tilesX][];
        for (int ty = 0; ty < tilesY; ty++)
        {
            for (int tx = 0; tx < tilesX; tx++)
            {
                int x0 = tx * tileSize, x1 = Math.Min(x0 + tileSize, w);
                int y0 = ty * tileSize, y1 = Math.Min(y0 + tileSize, h);
                int area = (x1 - x0) * (y1 - y0);

                var hist = new int[256];
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++)
                        hist[luma[y * w + x]]++;

                // Clip and redistribute excess uniformly
                int clipVal = Math.Max(1, (int)(clipLimit * area / 256f));
                int excess  = 0;
                for (int i = 0; i < 256; i++)
                {
                    if (hist[i] > clipVal) { excess += hist[i] - clipVal; hist[i] = clipVal; }
                }
                int bonus = excess / 256;
                for (int i = 0; i < 256; i++) hist[i] += bonus;

                // CDF → equalisation LUT
                var lut = new byte[256];
                int cdf = 0;
                for (int i = 0; i < 256; i++)
                {
                    cdf   += hist[i];
                    lut[i] = (byte)Math.Clamp(cdf * 255f / area, 0f, 255f);
                }
                luts[ty * tilesX + tx] = lut;
            }
        }

        // Step 3: apply with bilinear tile interpolation
        var outPixels = new SKColor[w * h];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                byte  oldLuma = luma[y * w + x];
                float txf     = ((float)x - tileSize * 0.5f) / tileSize;
                float tyf     = ((float)y - tileSize * 0.5f) / tileSize;
                int   tx0     = Math.Max(0, (int)txf);
                int   ty0     = Math.Max(0, (int)tyf);
                int   tx1     = Math.Min(tilesX - 1, tx0 + 1);
                int   ty1     = Math.Min(tilesY - 1, ty0 + 1);
                float fx      = Math.Clamp(txf - tx0, 0f, 1f);
                float fy      = Math.Clamp(tyf - ty0, 0f, 1f);

                float newLuma =
                    luts[ty0 * tilesX + tx0][oldLuma] * (1 - fx) * (1 - fy) +
                    luts[ty0 * tilesX + tx1][oldLuma] *      fx  * (1 - fy) +
                    luts[ty1 * tilesX + tx0][oldLuma] * (1 - fx) *      fy  +
                    luts[ty1 * tilesX + tx1][oldLuma] *      fx  *      fy;

                var   px    = pixels[y * w + x];
                float scale = oldLuma > 2f ? newLuma / oldLuma : 1f;
                outPixels[y * w + x] = new SKColor(
                    (byte)Math.Clamp(px.Red   * scale, 0f, 255f),
                    (byte)Math.Clamp(px.Green * scale, 0f, 255f),
                    (byte)Math.Clamp(px.Blue  * scale, 0f, 255f),
                    px.Alpha);
            }
        }

        var result = new SKBitmap(w, h);
        result.Pixels = outPixels;
        return result;
    }

    // ── Dispose ────────────────────────────────────────────────────────────

    public void Dispose()
    {
        if (_disposed) return;
        _detector?.Dispose();
        _classifier?.Dispose();
        _disposed = true;
    }
}
