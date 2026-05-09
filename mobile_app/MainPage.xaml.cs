using SeedCounter.Services;

namespace SeedCounter;

public partial class MainPage : ContentPage
{
    private readonly OnnxInferenceService _inference;
    private bool _modelsReady = false;
    private FileResult? _lastPhoto = null;
    private const string GuidancePrefKey = "guidance_dismissed";

    public MainPage(OnnxInferenceService inference)
    {
        InitializeComponent();
        _inference = inference;
        _ = LoadModelsAsync();

        // Only show guidance if user hasn't dismissed it before
        bool dismissed = Preferences.Default.Get(GuidancePrefKey, false);
        GuidanceOverlay.IsVisible = !dismissed;
    }

    // ── Model loading ──────────────────────────────────────────────────────

    private async Task LoadModelsAsync()
    {
        SetButtonsEnabled(false);
        StatusLabel.Text = "Loading ONNX models…";
        try
        {
            await _inference.InitializeAsync();
            _modelsReady = true;
            StatusLabel.Text = "Ready — tap Camera or Gallery";
            SetButtonsEnabled(true);
        }
        catch (Exception ex)
        {
            StatusLabel.Text = $"Model load failed: {ex.Message}";
        }
    }

    // ── Guidance overlay ───────────────────────────────────────────────────

    private void OnGuidanceDismissed(object? sender, EventArgs e)
    {
        Preferences.Default.Set(GuidancePrefKey, true);
        GuidanceOverlay.IsVisible = false;
    }

    // ── Button handlers ────────────────────────────────────────────────────

    private async void OnCameraClicked(object? sender, EventArgs e)
    {
        if (!_modelsReady) return;

        try
        {
            var photo = await MediaPicker.CapturePhotoAsync();
            if (photo is not null)
            {
                _lastPhoto = photo;
                SaveTrainingBtn.IsVisible = true;
                await RunAnalysisAsync(photo);
            }
        }
        catch (FeatureNotSupportedException)
        {
            await DisplayAlertAsync("Not supported", "Camera is not available on this device.", "OK");
        }
        catch (PermissionException)
        {
            await DisplayAlertAsync("Permission denied", "Camera permission is required.", "OK");
        }
    }

    private async void OnGalleryClicked(object? sender, EventArgs e)
    {
        if (!_modelsReady) return;

        var photos = await MediaPicker.Default.PickPhotosAsync();
        var photo  = photos?.FirstOrDefault();
        if (photo is not null)
        {
            _lastPhoto = photo;
            SaveTrainingBtn.IsVisible = true;
            await RunAnalysisAsync(photo);
        }
    }

    // ── Analysis pipeline ──────────────────────────────────────────────────

    private async Task RunAnalysisAsync(FileResult photo)
    {
        SetButtonsEnabled(false);
        LoadingOverlay.IsVisible = true;
        ResultsPanel.IsVisible   = false;
        StatusLabel.Text         = "Analysing…";

        try
        {
            using var stream = await photo.OpenReadAsync();
            var result = await _inference.AnalyzeAsync(stream);

            // Update counts
            TotalLabel.Text  = result.TotalCount.ToString();
            WholeLabel.Text  = result.WholeCount.ToString();
            BrokenLabel.Text = result.BrokenCount.ToString();

            // Display annotated image
            if (result.AnnotatedImageBytes is { Length: > 0 } bytes)
            {
                ResultImage.Source          = ImageSource.FromStream(() => new MemoryStream(bytes));
                ResultImage.IsVisible       = true;
                PlaceholderLayout.IsVisible = false;
            }

            ResultsPanel.IsVisible = true;
            StatusLabel.Text = $"Done — {result.TotalCount} seeds detected ({result.WholeCount} whole, {result.BrokenCount} broken)";

            // Auto-hide guidance after first successful analysis
            if (GuidanceOverlay.IsVisible)
                OnGuidanceDismissed(null, EventArgs.Empty);
        }
        catch (Exception ex)
        {
            StatusLabel.Text = $"Analysis failed: {ex.Message}";
        }
        finally
        {
            LoadingOverlay.IsVisible = false;
            SetButtonsEnabled(true);
        }
    }

    // ── Save for training ──────────────────────────────────────────────────

    private async void OnSaveForTrainingClicked(object? sender, EventArgs e)
    {
        if (_lastPhoto is null) return;

        try
        {
            string picturesPath = Environment.GetFolderPath(Environment.SpecialFolder.MyPictures);
            string targetDir    = Path.Combine(picturesPath, "SeedTraining");
            Directory.CreateDirectory(targetDir);

            string timestamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");
            string ext       = Path.GetExtension(_lastPhoto.FileName);
            if (string.IsNullOrEmpty(ext)) ext = ".jpg";
            string destPath  = Path.Combine(targetDir, $"seed_{timestamp}{ext}");

            using var srcStream  = await _lastPhoto.OpenReadAsync();
            using var destStream = File.Create(destPath);
            await srcStream.CopyToAsync(destStream);

            StatusLabel.Text = $"Saved: Pictures/SeedTraining/seed_{timestamp}{ext}";
        }
        catch (Exception ex)
        {
            StatusLabel.Text = $"Save failed: {ex.Message}";
        }
    }

    // ── Helpers ────────────────────────────────────────────────────────────

    private void SetButtonsEnabled(bool enabled)
    {
        CameraBtn.IsEnabled  = enabled;
        GalleryBtn.IsEnabled = enabled;
    }
}
