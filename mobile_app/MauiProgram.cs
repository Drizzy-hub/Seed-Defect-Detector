using Microsoft.Extensions.Logging;
using SeedCounter.Services;
using SkiaSharp.Views.Maui.Controls.Hosting;

namespace SeedCounter;

public static class MauiProgram
{
    public static MauiApp CreateMauiApp()
    {
        var builder = MauiApp.CreateBuilder();
        builder
            .UseMauiApp<App>()
            .UseSkiaSharp()
            .ConfigureFonts(fonts =>
            {
                fonts.AddFont("OpenSans-Regular.ttf",   "OpenSansRegular");
                fonts.AddFont("OpenSans-Semibold.ttf",  "OpenSansSemibold");
            });

        // Register the ONNX inference service as a singleton
        // (models are heavy — load once and reuse)
        builder.Services.AddSingleton<OnnxInferenceService>();
        builder.Services.AddSingleton<MainPage>();

#if DEBUG
        builder.Logging.AddDebug();
#endif

        return builder.Build();
    }
}
