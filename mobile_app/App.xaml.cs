using Microsoft.Extensions.DependencyInjection;

namespace SeedCounter;

public partial class App : Application
{
	public App()
	{
		InitializeComponent();
	}

	protected override Window CreateWindow(IActivationState? activationState)
	{
		// Resolve MainPage from DI so OnnxInferenceService is injected
		var mainPage = IPlatformApplication.Current!.Services.GetRequiredService<MainPage>();
		return new Window(new Shell { CurrentItem = mainPage });
	}
}